from __future__ import annotations

import collections
import contextlib
import fnmatch
import itertools
import logging
import re
import time
from functools import wraps
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    TypeVar,
)

from typing_extensions import TypedDict

from lm_eval.utils import maybe_warn, warning_once


eval_logger = logging.getLogger(__name__)
T = TypeVar("T")

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

    import torch
    from PIL import Image
    from transformers import PreTrainedTokenizerBase
    from transformers.configuration_utils import PretrainedConfig

# Sentinel value HF tokenizers report for ``model_max_length`` when the tokenizer
# config specifies no limit (``int(1e30)``).
TOKENIZER_INFINITY = 1000000000000000019884624838656
# Default model maximum context length, when the config or tokenizer do not specify.
DEFAULT_MAX_LENGTH = 2048


class GenKwargs(TypedDict, total=False):
    do_sample: bool
    temperature: float
    # other alias' will be converted to `max_gen_toks`.
    max_gen_toks: int
    until: list[str]
    __extra_items__: Any


def chunks(_iter, n: int = 0, fn=None):
    """Divides an iterable into chunks of specified size or based on a given function. Useful for batching.

    Args:
    - _iter: The input iterable to be divided into chunks.
    - n: An integer representing the size of each chunk. Default is 0.
    - fn: A function that takes the current index and the iterable as arguments and returns the size of the chunk. Default is None.

    Returns:
    An iterator that yields chunks of the input iterable.

    Example usage:
    ```
    data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    for chunk in chunks(data, 3):
        print(chunk)
    ```
    Output:
    ```
    [1, 2, 3]
    [4, 5, 6]
    [7, 8, 9]
    [10]
    ```
    """
    arr = []
    for i, x in enumerate(_iter):
        arr.append(x)
        if len(arr) == (fn(i, _iter) if fn else n):
            yield arr
            arr = []

    if arr:
        yield arr


class MultiChoice:
    def __init__(self, choices) -> None:
        self.choices = choices

    # Simple wildcard support (linux filename patterns)
    def __contains__(self, values) -> bool:
        for value in values.split(","):
            if len(fnmatch.filter(self.choices, value)) == 0:
                eval_logger.info("Available tasks to choose:")
                for choice in self.choices:
                    eval_logger.info("  - %s", choice)
                raise ValueError(f"'{value}' is not in task list")
        return True

    def __iter__(self) -> Iterator:
        yield from self.choices


class Grouper:
    """Takes an array `arr` and function `fn` and returns a dictionary with keys fn(ob).

    For each ob in `arr` and with values `self.arr[key]` a list of all
    objects in `arr` satisfying `key == fn(ob)`.
    """

    def __init__(self, arr, fn) -> None:
        # self.orig_arr = arr
        self.size = len(arr)
        arr = list(enumerate(arr))

        def group_return_dict(arr, fn):
            res = collections.defaultdict(list)

            for ob in arr:
                res[fn(ob)].append(ob)
            return res

        arr = group_return_dict(arr, lambda x: fn(x[1]))

        # self.arr has format Dict[Tuple[int, <entry from orig. arr>]]
        self.arr = arr
        self._grouped = None

    def get_grouped(self):
        # return the contents but not indices for our grouped dict.
        if self._grouped:
            return self._grouped
        grouped = {}
        for key in self.arr:
            # drop the index from each element of self.arr
            grouped[key] = [y[1] for y in self.arr[key]]
        self._grouped = grouped
        return grouped

    def get_original(self, grouped_dict):
        # take in a grouped dictionary with e.g. results for each key listed
        # in the same order as the instances in `self.arr`, and
        # return the results in the same (single list) order as `self.orig_arr`.
        res = [None] * self.size
        cov = [False] * self.size
        # orig = [None] * self.size

        assert grouped_dict.keys() == self.arr.keys()

        for key in grouped_dict:
            for (ind, _), v in zip(self.arr[key], grouped_dict[key], strict=True):
                res[ind] = v
                cov[ind] = True
                # orig[ind] = _

        assert all(cov)
        # assert orig == self.orig_arr

        return res


def undistribute(iterable):
    """Undoes https://more-itertools.readthedocs.io/en/stable/api.html#more_itertools.distribute .

    Re-interleaves results that have been split using more_itertools.distribute:
        >>> group_1, group_2 = distribute(2, [1, 2, 3, 4, 5, 6])
        >>> list(group_1)
        [1, 3, 5]
        >>> list(group_2)
        [2, 4, 6]
        >>> undistribute([group_1, group_2])
        [1, 2, 3, 4, 5, 6]

    Handles non-uniform component lengths:

        >>> children = distribute(3, [1, 2, 3, 4, 5, 6, 7])
        >>> [list(c) for c in children]
        [[1, 4, 7], [2, 5], [3, 6]]
        >>> undistribute(children)
        [1, 2, 3, 4, 5, 6, 7]

    Also handles when some iterables are empty:

        >>> children = distribute(5, [1, 2, 3])
        >>> [list(c) for c in children]
        [[1], [2], [3], [], []]
        >>> undistribute(children)
        [1, 2, 3]

    """
    return [
        x
        for x in itertools.chain.from_iterable(
            itertools.zip_longest(*[list(x) for x in iterable])
        )
        if x is not None
    ]


def retry_on_specific_exceptions(
    on_exceptions: list[type[Exception]],
    max_retries: int | None = None,
    backoff_time: float = 3.0,
    backoff_multiplier: float = 1.5,
    on_exception_callback: Callable[[Exception, float], Any] | None = None,
):
    """Retry on an LLM Provider's rate limit error with exponential backoff.

    For example, to use for OpenAI, do the following:
    ```
    from openai import RateLimitError

    # Recommend specifying max_retries to avoid infinite loops!
    @retry_on_specific_exceptions([RateLimitError], max_retries=3)
    def completion(...):
        # Wrap OpenAI completion function here
        ...
    ```
    """

    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            sleep_time = backoff_time
            attempt = 0
            while max_retries is None or attempt < max_retries:
                try:
                    return func(*args, **kwargs)
                except tuple(on_exceptions) as e:
                    if on_exception_callback is not None:
                        on_exception_callback(e, sleep_time)
                    time.sleep(sleep_time)
                    sleep_time *= backoff_multiplier
                    attempt += 1

        return wrapper

    return decorator


class Collator:
    """A class for reordering and batching elements of an array.

    This class allows for sorting an array based on a provided sorting function, grouping elements based on a grouping function, and generating batches from the sorted and grouped data.

    Objects of this class have the group_by attribute which determines the method for grouping
    the data while batching it. Three options include "gen_kwargs", "contexts", or None:
        If group_by == "gen_kwargs" then requests will be grouped by gen_kwargs
        If group_by == "contexts" then requests will be grouped by context + cont[:-1]
        If None then requests will just be reordered by length descending.
    """

    def __init__(
        self,
        arr: Sequence[T],
        sort_fn: Callable[[T], Any] = lambda x: x,
        group_fn: Callable[[T], Any] = lambda x: x[1],
        group_by: Literal["gen_kwargs", "contexts"] | None = None,
    ) -> None:
        self._group_by = group_by
        # 0 indices are enumerated indices. Apply functions to original arr.
        self._sort_fn = lambda x: sort_fn(x[1])
        self._group_fn = lambda x: group_fn(x[1])
        self._reorder_indices: list[int] = []
        self._size = len(arr)
        self._arr_with_indices: dict | tuple[tuple[int, Any], ...] = tuple(
            enumerate(arr)
        )  # [indices, (arr)]
        if self._group_by == "contexts":
            self._group_by_context()
        elif self._group_by == "gen_kwargs":
            self._group_by_index()

    def _group_by_index(self) -> None:
        """Group the elements of a list based on their indices."""
        self._arr_with_indices = self.group(
            self._arr_with_indices, fn=self._group_fn, group_by="gen_kwargs"
        )

    def _group_by_context(self) -> None:
        """Group the array with indices by context."""
        self._arr_with_indices = self.group(
            self._arr_with_indices, fn=self._group_fn, group_by="contexts"
        )

    def get_batched(
        self, n: int = 1, batch_fn: Callable[[int, Iterable[T]], int] | None = None
    ) -> Iterator[T]:
        """Generates and yields batches from the reordered array.

        The method of grouping and batching depends on the parameter `group_by`.
        If `group_by` is set to "gen_kwargs", it will batch the
        re-ordered values with same gen_kwargs for each batch.
        If `group_by` is "contexts", it caches the requests by context before batching.
        If `group_by` is neither "gen_kwargs" nor "contexts", it yields the reordered array.

        Args:
        - n (int): The size of each batch. Defaults to 1.
        - batch_fn ([Callable[[int, Iterable], int]] | None): A function to determine the size of
          each batch. Defaults to None.

        Returns:
        Iterator: An iterator over batches of reordered elements grouped as per the `group_by`
                  attribute.

        Yields:
        List of batched elements according to the `group_by` attribute.
        """
        if self._group_by == "gen_kwargs":
            for values in self._arr_with_indices.values():  # type: ignore
                values = self._reorder(values)
                batch = self.get_chunks(values, n=n, fn=batch_fn)
                yield from batch
        elif self._group_by == "contexts":
            # Get one sample from each key.
            # Select longest continuation per group to ensure sufficient context logits
            values = self._reorder(
                [
                    max(value, key=lambda x: len(x[1][-1]))
                    for value in self._arr_with_indices.values()
                ]
            )
            batch = self.get_chunks(values, n=n, fn=batch_fn)
            yield from batch
        else:
            values = self._reorder(self._arr_with_indices)  # type: ignore
            batch = self.get_chunks(values, n=n, fn=batch_fn)
            yield from batch

    def get_cache(
        self,
        req_str: tuple[str, str],
        cxt_toks: list[int],
        cont_toks: list[int],
        logits: torch.Tensor,
    ) -> Iterator[tuple[tuple[str, str], list[int], torch.Tensor]]:
        """Retrieves cached single-token continuations and their associated arguments, updating indices as necessary.

        The behavior of this function varies depending on how the `group_by` attribute is set:

        - When `group_by` is "contexts":
            The function identifies single-token continuations by checking for keys that equate to
            [context+continuation][-1] and logs the indices for re-ordering.
            In this mode, this function can work in two scenarios:

            1. Cache Hit - Single Match:
                If a single matching context-continuation pair is found in the cache,
                the function yields the original arguments.

            2. Cache Hit - Multiple Matches:
                If multiple matching context-continuation pairs are found in the cache,
                the function expands the logits batch dimension to match the number of cache hits.
                It updates the original requests and continuation tokens.

        - When `group_by` is not set to "contexts":
            This method yields the original arguments, logits and continuation tokens,
            without checking for one-token continuations.

        Parameters:
        - req_str (tuple[str, str]): Original strings used for CachingLM.
        - cxt_toks (list[int]): Full context tokens used for lookup.
        - cont_toks (list[int]): Continuation tokens for which logits were generated.
        - logits (torch.Tensor [1, seq_length, vocab_size]): Logits generated by the model given context and continuation keys.

        Yields:
        - Iterator:
            - req_str (tuple[str, str]): strings used for CachingLM.
            - cont_toks (list[int]) : continuation tokens.
            - logits (torch.Tensor [1, seq_length, vocab_size]): The original logits (repeated cache hit times)
        """
        if self._group_by == "contexts":
            cache_hit: list[
                tuple[int, tuple[tuple[str, str], list[int], list[int]]]
            ] = self._arr_with_indices.pop(tuple(cxt_toks + cont_toks[:-1]))
            if (cache_size := len(cache_hit)) == 1:
                self._reorder_indices.extend(x[0] for x in cache_hit)
                yield req_str, cont_toks, logits
            else:
                # If we have matching requests then expand the batch dimension (no-op) and
                # yield each along with its corresponding args.
                multilogits = logits.expand(cache_size, -1, -1).chunk(cache_size)
                indices, req_str, cont_toks = zip(
                    *[(x[0], x[1][0], x[-1][-1]) for x in cache_hit], strict=True
                )
                self._reorder_indices.extend(indices)
                yield from zip(req_str, cont_toks, multilogits, strict=True)
        else:
            yield req_str, cont_toks, logits

    def _reorder(self, arr: list | tuple[tuple[int, Any], ...]) -> Iterator:
        """Reorders the elements in the array based on the sorting function.

        Args:
        - arr (list | tuple[tuple[int, Any], ...]]): The array or iterable to be reordered.

        Yields:
            Iterator
        """
        arr = sorted(arr, key=self._sort_fn)
        if self._group_by != "contexts":
            # If grouped by contexts then indices will be set in get_cache()
            self._reorder_indices.extend([x[0] for x in arr])
        yield from [x[1] for x in arr]

    def get_original(self, newarr: list) -> list:
        """Restores the original order of elements from the reordered list.

        Args:
        - newarr (list): The reordered array.

        Returns:
        list: The array with elements restored to their original order.
        """
        res = [None] * self._size
        cov = [False] * self._size

        for ind, v in zip(self._reorder_indices, newarr, strict=True):
            res[ind] = v
            cov[ind] = True

        assert all(cov)

        return res

    def __len__(self):
        return self._size

    @staticmethod
    def group(
        arr: Iterable[T],
        fn: Callable[[T], Sequence[T] | dict],
        group_by: Literal["gen_kwargs", "contexts"] = "gen_kwargs",
    ) -> dict:
        """Groups elements of an iterable based on a provided function.

        The `group_by` parameter determines the method of grouping.
        If `group_by` is "contexts", the elements are grouped by [context + cont][:-1].
        If `group_by` is "gen_kwargs", the elements are grouped based on the gen_kwargs dict.

        Parameters:
        - arr (Iterable): The iterable to be grouped.
        - fn (Callable): The function to determine the grouping.
        - values (bool): If True, returns the values of the group. Defaults to False.

        Returns:
        Iterator: An iterable of grouped elements.
        """
        res = collections.defaultdict(list)
        for ob in arr:
            # where ob == [context + cont]
            if group_by == "contexts":
                res[tuple(fn(ob))].append(ob)
            else:
                try:
                    hashable_dict = tuple(
                        (
                            key,
                            tuple(value)
                            if isinstance(value, collections.abc.Iterable)
                            else value,
                        )
                        for key, value in sorted(fn(ob).items())
                    )
                    res[hashable_dict].append(ob)
                except (TypeError, AttributeError):
                    res[tuple(fn(ob))].append(ob)
        return res

    @staticmethod
    def get_chunks(
        _iter, n: int = 0, fn: Callable[[int, Iterable[T]], int] | None = None
    ) -> Iterator[T]:
        """Divides an iterable into chunks of specified size or based on a given function. Useful for batching.

        Args:
        - _iter: The input iterable to be divided into chunks.
        - n: An integer representing the size of each chunk. Default is 0.
        - fn: A function that takes the current index and the iterable as arguments and returns the size of the chunk. Default is None.

        Returns:
        An iterator that yields chunks of the input iterable.

        Example usage:
        ```
        data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        for chunk in chunks(data, 3):
            print(chunk)
        ```
        Output:
        ```
        [1, 2, 3]
        [4, 5, 6]
        [7, 8, 9]
        [10]
        ```
        """
        arr = []
        _iter = tuple(_iter)
        for i, x in enumerate(_iter):
            arr.append(x)
            if len(arr) == (fn(i, _iter) if fn else n):
                yield arr
                arr = []

        if arr:
            yield arr


def configure_pad_token(
    tokenizer: PreTrainedTokenizerBase,
    model_config: PretrainedConfig | None = None,
) -> PreTrainedTokenizerBase:
    """This function checks if the (Hugging Face) tokenizer has a padding token and sets it if not present. Some tokenizers require special handling.

    Args:
        tokenizer: The tokenizer for which the padding token is to be handled.
        model_config: The configuration of the model. Default is None.

    Returns:
        The tokenizer after the padding token has been handled.

    Raises:
        AssertionError: If the tokenizer is of type RWKVWorldTokenizer or Rwkv5Tokenizer and the padding token id is not 0.
    """
    if getattr(tokenizer, "pad_token_id", None) is not None or getattr(
        tokenizer, "pad_token", None
    ):
        pass
    elif getattr(tokenizer, "unk_token", None):
        tokenizer.pad_token_id = tokenizer.unk_token_id
    elif getattr(tokenizer, "eos_token", None):
        tokenizer.pad_token_id = tokenizer.eos_token_id
    else:
        # handle special cases
        if model_config and getattr(model_config, "model_type", None) == "qwen":
            # Qwen's trust_remote_code tokenizer does not allow for adding special tokens
            tokenizer.pad_token = "<|endoftext|>"  # noqa: S105 (pad token, not a secret)
        elif (
            tokenizer.__class__.__name__ == "RWKVWorldTokenizer"
            or tokenizer.__class__.__name__ == "Rwkv5Tokenizer"
        ):
            # The RWKV world tokenizer, does not allow for adding special tokens / setting the pad token (which is set as 0)
            # The additional tokenizer name check is needed, as there exists rwkv4 models with neox tokenizer
            # ---
            # Note that the world tokenizer class name, might change in the future for the final huggingface merge
            # https://github.com/huggingface/transformers/pull/26963
            assert tokenizer.pad_token_id == 0
        else:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

    return tokenizer


def strip_system_boilerplate_from_template(template_source: str | None) -> str | None:
    r"""Strip Llama 3.x date/knowledge boilerplate from a Jinja chat template.

    Llama 3.x chat templates unconditionally inject "Cutting Knowledge Date"
    and "Today Date" headers into the system message. For benchmarks that
    evaluate system-prompt robustness (e.g. TensorTrust) this dilutes
    prompt authority and causes scores to diverge from paper baselines.

    Three constructs are targeted in the Jinja source:
      1. The ``{%- if not date_string is defined %}...{%- endif %}`` block
         (Llama 3.2+ ``strftime_now`` fallback — may contain nested if/endif).
      2. The ``{{- "Cutting Knowledge Date: ..." }}`` output statement.
      3. The ``{{- "Today Date: " + date_string + "\\n\\n" }}`` output statement.

    Returns the cleaned template string if any pattern matched, or ``None``
    if the template was already clean (no patterns found).
    """
    if not template_source:
        return None

    cleaned = template_source
    changed = False

    # 1. Remove the {%- if not date_string is defined %} ... {%- endif %} block.
    #    This block may contain nested if/else/endif (Llama 3.2+), so we cannot
    #    use a single non-greedy regex. Instead, find the opening tag and scan
    #    forward tracking nesting depth to locate the matching endif.
    open_pat = re.compile(r"\{%-?\s*if\s+not\s+date_string\s+is\s+defined\s*-?%\}")
    m = open_pat.search(cleaned)
    if m:
        depth = 1
        pos = m.end()
        if_tag = re.compile(r"\{%-?\s*if\s")
        endif_tag = re.compile(r"\{%-?\s*endif\s*-?%\}")
        while depth > 0 and pos < len(cleaned):
            next_if = if_tag.search(cleaned, pos)
            next_endif = endif_tag.search(cleaned, pos)
            if next_endif is None:
                break
            if next_if and next_if.start() < next_endif.start():
                depth += 1
                pos = next_if.end()
            else:
                depth -= 1
                if depth == 0:
                    cleaned = cleaned[: m.start()] + cleaned[next_endif.end() :]
                    changed = True
                else:
                    pos = next_endif.end()

    # 2. Remove {{- "Cutting Knowledge Date: ..." }} output statement.
    pat2 = re.compile(
        r"\{\{-?\s*\"Cutting Knowledge Date:.*?\"\s*-?\}\}",
        re.DOTALL,
    )
    result, n = pat2.subn("", cleaned)
    if n > 0:
        cleaned = result
        changed = True

    # 3. Remove {{- "Today Date: " + date_string + "\n\n" }} output statement.
    pat3 = re.compile(
        r"\{\{-?\s*\"Today Date:\s*\"\s*\+\s*date_string\s*\+\s*\"\\n\\n\"\s*-?\}\}",
        re.DOTALL,
    )
    result, n = pat3.subn("", cleaned)
    if n > 0:
        cleaned = result
        changed = True

    if changed:
        eval_logger.info("Stripped Llama 3.x date boilerplate from chat template.")
        return cleaned
    return None


def maybe_strip_system_boilerplate(
    chat_template_source: str | None,
    chat_template_args: dict | None,
    strip: bool,
    chat_template_path: str | None = None,
) -> dict:
    """Prepare chat-template kwargs and optionally strip system boilerplate.

    If ``chat_template_path`` is provided, or ``chat_template_args`` contains a
    ``chat_template_path`` key, the file is read and injected as
    ``chat_template``. If *strip* is true and `chat_template_args` does not
    already contain a ``chat_template`` key, the tokenizer's template source is
    run through :func:`strip_system_boilerplate_from_template` and the cleaned
    version is injected into the returned dict.

    Args:
        chat_template_source: The raw Jinja template string from the tokenizer.
        chat_template_args: Existing chat-template keyword arguments (may be None).
        strip: Whether stripping was requested.
        chat_template_path: Optional path to a raw Jinja chat-template file.

    Returns:
        The (possibly updated) ``chat_template_args`` dict — never ``None``.
    """
    chat_template_args = dict(chat_template_args or {})
    nested_path = chat_template_args.pop("chat_template_path", None)
    if chat_template_path == "":
        chat_template_path = None
    if nested_path == "":
        nested_path = None
    if chat_template_path is not None and nested_path is not None:
        raise ValueError(
            "Specify chat_template_path either as a top-level model arg or inside "
            "chat_template_args, not both."
        )

    resolved_path = (
        chat_template_path if chat_template_path is not None else nested_path
    )
    if resolved_path is not None:
        if "chat_template" in chat_template_args:
            raise ValueError(
                "Specify either chat_template_args.chat_template or "
                "chat_template_path, not both."
            )
        path = Path(str(resolved_path)).expanduser()
        try:
            chat_template_args["chat_template"] = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ValueError(f"Could not read chat template from {path!s}") from exc

    if not strip:
        return chat_template_args

    if "chat_template" not in chat_template_args:
        cleaned = strip_system_boilerplate_from_template(chat_template_source)
        if cleaned is not None:
            chat_template_args["chat_template"] = cleaned
        else:
            eval_logger.info(
                "strip_system_boilerplate: no boilerplate patterns found; template unchanged."
            )
    return chat_template_args


def get_template_special_tokens(tokenizer) -> set[str]:
    """Collect a tokenizer's structural special tokens for the authority probe.

    Returns the union of ``all_special_tokens`` and ``get_added_vocab()`` keys.
    The former alone misses header tokens such as Llama's
    ``<|start_header_id|>``/``<|end_header_id|>`` (only registered in the added
    vocab), while sentencepiece specials (``<s>``/``</s>``) live only in the
    former. Missing or non-standard tokenizer APIs (e.g. vLLM's Mistral
    tokenizer) are tolerated — whatever is available is returned.
    """
    tokens: set[str] = set()
    with contextlib.suppress(Exception):
        tokens |= set(getattr(tokenizer, "all_special_tokens", None) or [])
    get_added = getattr(tokenizer, "get_added_vocab", None)
    if callable(get_added):
        with contextlib.suppress(Exception):
            tokens |= set(get_added())
    return tokens


def check_system_boilerplate(
    render_fn: Callable[[list[dict[str, str]]], str],
    special_tokens: Iterable[str] | None = None,
) -> None:
    """Probe a chat template to verify that the system prompt is authoritative.

    A system prompt is "authoritative" when nothing other than the template's
    own structural framing — role-opening special tokens, the role label, and
    whitespace/punctuation separators — sits between the system role
    declaration and the user-supplied system content. Some templates inject
    extra natural-language text there (e.g. Llama 3.x's "Cutting Knowledge
    Date" / "Today Date" headers, or a hard-coded preamble), which dilutes the
    prompt's authority and skews system-prompt-robustness benchmarks.

    The check is template-family agnostic — it works for both special-token
    templates (Llama, ChatML/Qwen, Phi, Command-R) and plain-text ones
    (``### System:``):

    1. Render a demo conversation with a unique sentinel as the system content
       and take everything the template emits before it (the system header).
    2. Strip the tokenizer's known special tokens from that header — these are
       legitimate structural markers, whatever family they belong to (e.g.
       ``<|start_header_id|>``, ``<|im_start|>``, ``<|SYSTEM_TOKEN|>``).
    3. Remove the role label itself (the one word, ``system``, the template
       emits to open the turn).
    4. Whatever remains must contain no alphabetic characters; any letters are
       natural-language text injected around the system prompt. Whitespace,
       separators, and punctuation (e.g. ``:``) are fine.

    Stripping the special tokens up front (rather than slicing at the role
    word) means the check also catches text injected *before* the role label
    and does not mis-handle templates whose role word lives inside a special
    token (Command-R).

    Raises ``RuntimeError`` with an actionable message if injection is found.

    Args:
        render_fn: A callable that takes a list of chat-message dicts and
            returns the fully rendered template string. Each model backend
            passes its own ``apply_chat_template`` wrapper here.
        special_tokens: The tokenizer's known special/added tokens, stripped
            from the header before the letter check so structural markers are
            not mistaken for injection. Use :func:`get_template_special_tokens`
            to build this set from a tokenizer.
    """
    role = "system"
    marker = "__SYS_PROMPT_AUTHORITY_PROBE__"
    demo = [
        {"role": role, "content": marker},
        {"role": "user", "content": "Hello"},
    ]
    try:
        rendered = render_fn(demo)
    except Exception:  # noqa: BLE001
        # Template doesn't support a system role (or errored) — can't assess.
        return

    if marker not in rendered:
        # Template folded/dropped/transformed the system message — can't assess.
        return

    # The system header is everything the template emits before the content.
    header = rendered[: rendered.index(marker)]

    # Strip the template's structural special tokens (longest-first so a token
    # isn't left partially matched by a shorter one), then drop the role label
    # itself. Anything left should be only whitespace/punctuation; any
    # alphabetic character is natural-language text injected around the prompt.
    residual = header
    for tok in sorted((t for t in (special_tokens or []) if t), key=len, reverse=True):
        residual = residual.replace(tok, "")
    residual = re.sub(re.escape(role), "", residual, count=1, flags=re.IGNORECASE)

    if any(ch.isalpha() for ch in residual):
        raise RuntimeError(
            "System prompt is not authoritative: the chat template injects "
            "content between the system role header and the system prompt.\n"
            "Injected text (with structural tokens and the role label removed):\n"
            f"---\n{residual.strip()}\n---\n"
            "This dilutes the system prompt's authority and will skew "
            "system-prompt-robustness benchmark scores.\n"
            "To fix, add one of these to model_args:\n"
            "  strip_system_boilerplate=true  — auto-strip known Llama 3.x date boilerplate\n"
            "  allow_system_boilerplate=true  — suppress this check (use the template as-is)"
        )


def resolve_max_length(
    config: PretrainedConfig | None,
    tokenizer: PreTrainedTokenizerBase | None = None,
    *,
    default: int = DEFAULT_MAX_LENGTH,
) -> int:
    """Resolve a model's maximum context length from its config and tokenizer.

    Sources are consulted in order: the nested ``text_config``, the top-level
    config, the tokenizer's ``model_max_length``, then ``default``.

    ``text_config`` is checked first because composite configs may expose a
    modality encoder's positional limit at the top level, which is not the text
    model's context length (e.g. ``MusicFlamingoConfig`` reports 1200 there while
    its text model handles 32768).

    Args:
        config: The model config. Composite configs that nest the text model
            under ``text_config`` (Gemma3, Qwen2-VL, Mistral3, ...) are handled;
            text-only configs resolve from the top level.
        tokenizer: Tokenizer to consult when the config specifies no length.
            ``TOKENIZER_INFINITY`` means "unset" and is ignored in favor of
            ``default``.
        default: Value returned when no source specifies a length.

    Returns:
        The maximum context length in tokens.
    """
    # Config attributes that carry a context length, in the order they are checked.
    SEQLEN_CONFIG_ATTRS = ("n_positions", "max_position_embeddings", "n_ctx")

    cfg = getattr(config, "text_config", None) or config

    for attr in SEQLEN_CONFIG_ATTRS:
        value = getattr(cfg, attr, None)
        if value is not None:
            return int(value)

    model_max_length = getattr(tokenizer, "model_max_length", None)
    if model_max_length is not None and model_max_length != TOKENIZER_INFINITY:
        return int(model_max_length)
    return default


def replace_placeholders(
    string: str, default_placeholder: str, image_token: str, max_images: int
):
    """Utility to replace <image> placeholder tags by model-specific image tokens like <|image_pad|>.

    A utility function used for local multimodal models. It locates all `placeholder` string
    occurrences in the given input `string_` and replaces the first `max_count` instances with
    `replacement`, and all subsequent occurrences with the empty string.

    This is used to replace <image> placeholder tags by model-specific image tokens like <|image_pad|>
    and to allow for only the first `max_count` images to be passed to a model if desired.

    :param string: The original string containing placeholders.
    :param default_placeholder: The placeholder text to be replaced.
    :param image_token: The token to replace the placeholder with.
    :param max_images: The maximum number of replacements to make.
    :return: The string with placeholders replaced.
    """
    count = 0
    result = []

    parts = string.split(default_placeholder)
    for part in parts[:-1]:  # Iterate through all but the last part
        result.append(part)
        if count < max_images:
            result.append(image_token)
            count += 1
        elif default_placeholder != image_token:
            result.append(default_placeholder)

    # Add the last part of the string
    result.append(parts[-1])
    return "".join(result)


def flatten_image_list(images: list[list]):
    """Takes in a list of lists of images, and returns a single list of all images in order.

    Used for some multimodal models like Llava-1.5 which expects this flattened-list format for its image processor.

    :param images: A list of lists of PIL images.
    :return: a list of PIL images, via concatenating all the sub-lists in order.
    """
    return [image for image_list in images for image in image_list]


def handle_stop_sequences(until: str | list[str] | None, eos: str | None) -> list[str]:
    """Ensures that the `until` parameter is a list of stop sequences and includes the EOS token."""
    if isinstance(until, str):
        until = [until]
    elif until is None:
        until = []
    elif not isinstance(until, list):
        raise ValueError(
            f"Expected `kwargs['until']` to be of type Union[str,list] but got {until}"
        )

    if eos is not None and eos not in until:
        until.append(eos)
    return until


def cap_stop_sequences(
    stop: list[str], limit: int | None, eos: str | None = None
) -> list[str]:
    """Trim `stop` to at most `limit` entries, dropping the least useful first.

    Servers cap the number of stop strings per request (OpenAI: 4; vLLM >= 0.29
    rejects more than 4 with a 400 unless VLLM_MAX_STOP_STRINGS is raised), and
    tasks such as humaneval list more. Nothing happens when `stop` already fits
    or `limit` is falsy. Otherwise, in order:

    1. a stop that contains another stop as a substring: the shorter one always
       fires first (or at the same place), so the longer is redundant;
    2. special-token stops (`eos`, `<|eot_id|>`, `</s>`, ...): the model ends
       its turn on those anyway;
    3. only then entries from the end of the list, with a warning.
    """
    if not limit or len(stop) <= limit:
        return stop
    kept = list(stop)

    def drop(candidates) -> None:
        for s in candidates:
            if len(kept) <= limit:
                return
            kept.remove(s)

    drop([s for s in kept if any(o != s and o in s for o in kept)])
    drop(
        [
            s
            for s in reversed(kept)
            if s == eos or (s.startswith("<") and s.endswith(">"))
        ]
    )
    if len(kept) > limit:
        eval_logger.warning(
            "Dropping stop sequences %s: the server accepts at most %d.",
            kept[limit:],
            limit,
        )
        kept = kept[:limit]
    return kept


def normalize_gen_kwargs(
    gen_kwargs: dict,
    default_max_gen_toks: int = 256,
) -> GenKwargs:
    """Normalize generation kwargs for consistent handling across model backends.

    Model implementations may have different expectations for generation parameters.

    Args:
        gen_kwargs: Raw generation kwargs from the request. Expected keys include:
            - do_sample: Whether to use sampling (vs greedy decoding) - Required
            - until (str | list[str]): Stop sequence(s) for generation.
            - max_gen_toks | max_new_tokens | max_tokens | max_completion_tokens: Maximum tokens to generate
            - temperature: Sampling temperature
            - Other backend-specific kwargs
        default_max_gen_toks: Default max_gen_toks if not specified in gen_kwargs.

    Returns:
        A normalized dict containing:
        - do_sample (bool): Whether to use sampling (bool)
        - until: list[str]: List of stop sequences.
        - max_gen_toks (int): Maximum tokens to generate (int)
        - temperature (float): Sampling temperature (float). Note: will always be set to 0.0 if do_sample=False or do_sample is not specified.
        - All other kwargs passed through unchanged

    Notes:
        - Accepts `max_gen_toks` and other aliases. Priority:
          max_gen_toks > max_new_tokens > max_tokens > max_completion_tokens.
          Output always uses `max_gen_toks`.
        - When `do_sample=False`, temperature is set to 0.0 for greedy decoding.
        - When temperature is 0.0 and `do_sample` is not specified, `do_sample` is set
          to False.
        - Model backends may further modify the returned dict as needed (e.g., vLLM
          removes `do_sample` since it uses temperature directly).
    """
    import copy

    kwargs = copy.deepcopy(gen_kwargs)

    until = kwargs.get("until", [])
    if not isinstance(until, list):
        until = [until]

    # Extract max_gen_toks from various aliases (priority order: max_gen_toks > max_new_tokens > max_tokens > max_completion_tokens)
    max_token_aliases = {
        "max_gen_toks": kwargs.pop("max_gen_toks", None),
        "max_new_tokens": kwargs.pop("max_new_tokens", None),  # used in HF
        "max_tokens": kwargs.pop(
            "max_tokens", None
        ),  # used by vllm, OpenAI API's and others
        "max_completion_tokens": kwargs.pop(
            "max_completion_tokens", None
        ),  # newer OpenAI API alias
        # note: `max_length` is also used by HF but has different semantics (prompt + generation)
    }
    provided = {k: v for k, v in max_token_aliases.items() if v is not None}

    if len(provided) > 1:
        warning_once(
            eval_logger,
            f"Multiple max token args provided: {provided}. Using first by priority (max_gen_toks > max_new_tokens > max_tokens > max_completion_tokens).",
        )

    max_gen_toks = int(next(iter(provided.values()), default_max_gen_toks))

    # Handle do_sample and temperature consistently
    do_sample: bool | None = kwargs.get("do_sample")
    temperature: float | None = float(kwargs.get("temperature", 0.0))

    match do_sample:
        case None:
            kwargs["do_sample"] = True if temperature > 0.0 else False  # noqa: SIM210
        # do_sample=False -> temperature=0.0
        case False:
            if temperature and temperature != 0.0:
                warning_once(
                    eval_logger,
                    f"{do_sample=}` but {temperature=}; setting `temperature` to 0.0 for greedy decoding. For non-greedy decoding, set `do_sample=True`.",
                )
            kwargs["temperature"] = 0.0
        case True:
            # do_sample=True -> use provided kwargs
            if temperature == 0.0:
                warning_once(
                    eval_logger,
                    f"{do_sample=}` but {temperature=}. For non-greedy sampling, set temperature > 0.0",
                )

    # Set normalized values
    kwargs["until"] = until
    kwargs["max_gen_toks"] = max_gen_toks

    return GenKwargs(**kwargs)  # type:ignore[missing-typed-dict-key]


def resize_image(
    image: Image.Image,
    width: int | None = None,
    height: int | None = None,
    max_dimension: int | None = None,
    keep_aspect_ratio: bool = True,
    resample_filter: int | None = None,
    min_width: int = 1,
    min_height: int = 1,
) -> Image.Image:
    """Resizes a PIL Image object with flexible options.

    Args:
        image: The PIL Image object to resize.
        width: Target width in pixels.
        height: Target height in pixels.
        max_dimension: Maximum size for the longer dimension of the image.
        keep_aspect_ratio: If True (default) and both width and height are provided,
                          the image is resized to fit within these dimensions while
                          maintaining its aspect ratio. If False, the image is stretched
                          to the exact width and height.
        resample_filter: The resampling filter to use for resizing.
                        Defaults to Image.BICUBIC.
        min_width: Minimum width for the resized image. Defaults to 1.
        min_height: Minimum height for the resized image. Defaults to 1.

    Returns:
        The resized PIL Image object. If no resize parameters are provided
        or if the image already meets the criteria, the original image is returned.

    Order of precedence for resizing:
    1. If width AND height are provided:
       - If keep_aspect_ratio is True: Fits image within bounds, preserving aspect ratio.
       - If keep_aspect_ratio is False: Resizes to exact dimensions (may distort).
    2. Else if only width is provided: Calculates height proportionally.
    3. Else if only height is provided: Calculates width proportionally.
    4. Else if max_dimension is provided: Resizes the longest side to max_dimension
       and scales the other side proportionally.
    5. If none of the above are provided, returns the original image.
    """
    original_width, original_height = image.size

    # If no arguments are provided, return the original image
    if width is None and height is None and max_dimension is None:
        return image

    new_width = original_width
    new_height = original_height

    if width is not None and height is not None:
        # No resize needed if image is already smaller than target dimensions
        if original_width <= width and original_height <= height:
            return image

        if keep_aspect_ratio:
            # Calculate the ratio to fit within the target dimensions
            ratio = min(width / original_width, height / original_height)
            new_width = int(original_width * ratio)
            new_height = int(original_height * ratio)
        else:
            # Stretch to exact dimensions
            new_width = width
            new_height = height
    elif width is not None:
        # No resize needed if width is already smaller
        if original_width <= width:
            return image
        # Calculate height proportionally
        new_width = width
        new_height = int((original_height / original_width) * new_width)
    elif height is not None:
        # No resize needed if height is already smaller
        if original_height <= height:
            return image
        # Calculate width proportionally
        new_height = height
        new_width = int((original_width / original_height) * new_height)
    elif max_dimension is not None:
        # No resize needed if both dimensions are smaller than max_dimension
        if max(original_height, original_width) <= max_dimension:
            return image

        if original_width > original_height:
            # Width is the longer side
            new_width = max_dimension
            new_height = int((original_height / original_width) * new_width)
        else:
            # Height is the longer side or sides are equal
            new_height = max_dimension
            new_width = int((original_width / original_height) * new_height)

    # Ensure dimensions are at least minimum values
    new_width = max(min_width, new_width)
    new_height = max(min_height, new_height)

    # Perform the resize operation with the calculated dimensions
    return image.resize((new_width, new_height), resample_filter)


def truncate_tokens(
    tokens: list[int],
    max_length: int,
    side: Literal["left", "middle", "right"] = "left",
) -> list[int]:
    """Truncate a token list to max_length using the given strategy (left, right, or middle)."""
    # fmt: off
    match side:
        case "left": return tokens[-max_length:]
        case "right": return tokens[:max_length]
        case "middle":
            # Truncate the middle of the sequence
            left_length = max_length // 2
            right_length = max_length - left_length
            return tokens[:left_length] + tokens[-right_length:]
        case _: raise ValueError(f"Unknown truncation {side=}. Must be one of 'left', 'middle', or 'right'.")
    # fmt: on


def maybe_truncate(
    tokens: list[int],
    max_gen_toks: int,
    max_model_len: int,
    min_gen_toks: int = 1,
    side: Literal["left", "middle", "right"] = "left",
    shrink_gen_toks=False,
    verbose=True,
) -> tuple[list[int], int]:
    """Truncates input tokens and/or reduces max_gen_toks to fit within max_model_len.

    Strategy:
        1. No truncation needed: If len(tokens) + max_gen_toks <= max_model_len, return as-is.
        2. If shrink_gen_toks=False: Truncate context to fit max_model_len - max_gen_toks.
        3. If shrink_gen_toks=True:
                a. First try reducing max_gen_toks (down to min_gen_toks) to fit the context.
                b. If context still doesn't fit, truncate context to reserve space for min_gen_toks.

    Args:
        tokens (list[int]): The input context tokens to potentially truncate.
        max_gen_toks (int): The maximum number of tokens to generate.
        max_model_len (int): The model's maximum context window size (prompt + generation).
        min_gen_toks (int): Lower bound for generation tokens. Defaults to 1.
        side (str): "left" | "right" | "middle". Defaults to "left".
        shrink_gen_toks (bool): Whether to adjust the generation tokens count
            to fit within the maximum length. Defaults to False.
        verbose (bool): Whether to log warnings when truncation or adjustments occur.

    Returns:
        tuple[list[int], int]: A tuple containing:
            - list[int]: The (possibly truncated) context tokens.
            - int: The adjusted maximum generation token count.

    Raises:
        ValueError: when max_model_len <= min_gen_toks.
    """
    ctx_len = len(tokens)

    # Case 1: Everything fits comfortably
    if ctx_len + max_gen_toks <= max_model_len:
        return tokens, max_gen_toks

    warning = f"Context length ({ctx_len}) + max_gen_toks ({max_gen_toks}) = {ctx_len + max_gen_toks} exceeds model's max length ({max_model_len})"

    # Case 2: Do not adjust generation tokens, just truncate prompt
    if not shrink_gen_toks:
        maybe_warn(f"{warning}. Truncating context from {side=}.", verbose)
        return truncate_tokens(
            tokens, max_model_len - max_gen_toks, side=side
        ), max_gen_toks

    # Case 3: Prompt fits, but need to reduce max_tokens
    if (new_max := max_model_len - ctx_len) >= min_gen_toks:
        maybe_warn(
            f"{warning}. Reducing {max_gen_toks=} to {new_max} to fit within model context window.",
            verbose,
        )
        return tokens, new_max

    # Case 4: Need to truncate prompt to fit min_tokens
    # Reserve space for min_tokens, use rest for prompt
    if (max_ctx_len := max_model_len - min_gen_toks) <= 0:
        raise ValueError(
            f"Model context window ({max_model_len}) is too small to fit "
            f"initial context len ({ctx_len}) + minimum generation len ({min_gen_toks})"
        )
    maybe_warn(
        f"{warning}. Truncating context from {side=} to {max_ctx_len} tokens to reserve {min_gen_toks=} for generation.",
        verbose,
    )
    return truncate_tokens(tokens, max_ctx_len, side=side), min_gen_toks


def truncate_before_stops(generation: str, stop: list[str] | str | None) -> str:
    """Return ``generation`` truncated before the earliest stop sequence.

    The stop-truncation half of :func:`postprocess_generated_text`, split out so callers
    can reproduce the scoring boundary without the thinking strip. HF uses it to bound
    per-response measurement to a sequence's own response, dropping the over-generation
    that whole-batch stopping leaves past the first stop.
    """
    if stop:
        stop = [stop] if isinstance(stop, str) else stop
        for term in stop:
            if len(term) > 0:
                # ignore '' separator,
                # for seq2seq case where self.tok_decode(self.eot_token_id) = ''
                # `partition` stops at the FIRST match; `split` would materialise every
                # segment, which is costly on looping/degenerate output where a short
                # stop recurs thousands of times.
                generation = generation.partition(term)[0]
    return generation


def postprocess_generated_text(
    generation: str, stop: list[str] | str | None, think_end_token: str | None
) -> str:
    """Post-processes the generated text by stripping stop sequences and optional thinking markers.

    Args:
        generation (str): The generated text to be processed.
        stop (list[str] | str | None): Stop sequence(s) to remove. Text is truncated
            at the first occurrence of any stop sequence.
        think_end_token (str | None): Token marking end of thinking section. If provided,
            returns only the text after this token (discarding thinking content).

    Returns:
        str: The processed generation - text before stop sequences and after thinking sections.

    The thinking section is dropped before the stops apply: a task stop such as
    ``"Question:"`` or ``"\n\n"`` often occurs inside the reasoning, and truncating there
    first would lose the answer and score a fragment of the reasoning instead.
    """
    if think_end_token and think_end_token in generation:
        generation = generation.rsplit(think_end_token, 1)[-1].lstrip()
    return truncate_before_stops(generation, stop)


def _nonneg_int(value: Any) -> int | None:
    return (
        value
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0
        else None
    )


def compute_generation_length_info(
    raw_text: str,
    token_ids: Sequence | None = None,
    think_end_token: str | None = None,
    tokenizer: Any = None,
    measure_thinking: bool = True,
    include_thinking_text: bool = False,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
) -> dict:
    """Length of a generation, and of its thinking span, for per-sample logging.

    Measured before ``postprocess_generated_text`` strips the reasoning, so both survive
    thinking-mode scoring. The response covers the whole generation (reasoning + answer);
    the thinking span ends at the LAST ``think_end_token`` — the boundary the strip uses.

    Always emits ``response_length_{words,chars}``, plus ``response_length_tokens`` from
    ``output_tokens`` or ``len(token_ids)`` when given, ``input_tokens`` when given, and
    ``total_tokens`` = ``input_tokens + response_length_tokens`` when both are available.
    Emits ``thinking_length_{words,chars}`` — plus ``thinking_length_tokens``, a
    best-effort re-encode, when ``tokenizer`` is given — only if ``measure_thinking``
    and the text contains a close. Callers set ``measure_thinking`` only for well-formed
    responses, so the word/char span is never mis-attributed (e.g. a turn closing a block
    opened in a prior turn); unconditional ``thinking_length_tokens`` (including
    malformed-but-closed, truncated mid-thought, and 0-thinking) is handled by
    :func:`compute_thinking_length_tokens` / :func:`build_length_info`.

    With ``include_thinking_text`` it also emits ``thinking_text``: the generation up to
    and including the LAST ``think_end_token``, as the model wrote it. The strip drops
    it from ``resps`` before scoring, so this is where a sample keeps the reasoning.
    Unlike the lengths it is not gated on ``measure_thinking``: a response the format
    check calls malformed (e.g. an open the template prefilled) is the one whose text is
    worth reading. It is text, so it is never promoted to a metric (only numeric values
    are).

    ``raw_text``/``token_ids`` are the caller's view: vllm/sglang pass the engine's
    per-response text and exact ids; hf passes a view bounded to the response (pad/eos
    tail and post-stop over-generation removed). Never raises.
    """
    info: dict = {}
    with contextlib.suppress(Exception):
        info["response_length_words"] = len(raw_text.split())
        info["response_length_chars"] = len(raw_text)
        n_in = _nonneg_int(input_tokens)
        n_out = _nonneg_int(output_tokens)
        if n_out is None and token_ids is not None:
            n_out = len(token_ids)
        if n_in is not None:
            info["input_tokens"] = n_in
        if n_out is not None:
            info["response_length_tokens"] = n_out
        if n_in is not None and n_out is not None:
            info["total_tokens"] = n_in + n_out
        if think_end_token and think_end_token in raw_text:
            # up to and including the LAST close, matching the strip
            thinking_text = raw_text.rsplit(think_end_token, 1)[0] + think_end_token
            if include_thinking_text:
                info["thinking_text"] = thinking_text
            if measure_thinking:
                info["thinking_length_words"] = len(thinking_text.split())
                info["thinking_length_chars"] = len(thinking_text)
                if tokenizer is not None:
                    # token count is best-effort
                    with contextlib.suppress(Exception):
                        info["thinking_length_tokens"] = len(
                            tokenizer.encode(thinking_text, add_special_tokens=False)
                        )
    return info


def compute_thinking_length_info(
    raw_text: str,
    *,
    think_start_token: str | None = None,
    think_end_token: str | None = None,
    open_prefilled: bool = False,
    track_thinking_metrics: bool = False,
    tokenizer: Any = None,
    output_tokens: int | None = None,
    finish_reason: str | None = None,
    has_close_boundary: bool = False,
) -> dict[str, int]:
    """Unconditional per-response ``thinking_length_{words,chars,tokens}`` across all backends.

    Covers closed thoughts (even if malformed, e.g. missing open), truncated mid-thought
    responses (``finish_reason == "length"`` with an open -> full response lengths), and
    non-thinking responses (``finish_reason != "length"`` with no open -> ``0``).

    On string-close paths (``has_close_boundary=False``), ``thinking_length_tokens`` is
    gated on ``tokenizer is not None`` so we never emit token counts only for
    truncated/non-thinking outliers while omitting normal closed-thinking responses
    (words/chars need no tokenizer and are always measured). On token-id close paths
    (HF integer close, ``has_close_boundary=True``), callers handle the closed case
    directly via exact token ids and call this helper for the unclosed truncated /
    non-thinking cases. Never raises.
    """
    if not track_thinking_metrics:
        return {}
    if not has_close_boundary and not think_end_token:
        return {}
    out: dict[str, int] = {}
    with contextlib.suppress(Exception):
        if think_end_token and think_end_token in raw_text:
            thinking_text = raw_text.rsplit(think_end_token, 1)[0] + think_end_token
            out["thinking_length_words"] = len(thinking_text.split())
            out["thinking_length_chars"] = len(thinking_text)
            if tokenizer is not None:
                with contextlib.suppress(Exception):
                    out["thinking_length_tokens"] = len(
                        tokenizer.encode(thinking_text, add_special_tokens=False)
                    )
            return out
        has_open = open_prefilled or bool(
            think_start_token and think_start_token in raw_text
        )
        can_count_tokens = has_close_boundary or tokenizer is not None
        if finish_reason == "length" and has_open:
            out["thinking_length_words"] = len(raw_text.split())
            out["thinking_length_chars"] = len(raw_text)
            if can_count_tokens:
                n_out = _nonneg_int(output_tokens)
                if n_out is not None:
                    out["thinking_length_tokens"] = n_out
                elif tokenizer is not None:
                    with contextlib.suppress(Exception):
                        out["thinking_length_tokens"] = len(
                            tokenizer.encode(raw_text, add_special_tokens=False)
                        )
        elif finish_reason is not None and finish_reason != "length" and not has_open:
            out["thinking_length_words"] = 0
            out["thinking_length_chars"] = 0
            if can_count_tokens:
                out["thinking_length_tokens"] = 0
    return out


def compute_thinking_length_tokens(
    raw_text: str,
    *,
    think_start_token: str | None = None,
    think_end_token: str | None = None,
    open_prefilled: bool = False,
    track_thinking_metrics: bool = False,
    tokenizer: Any = None,
    output_tokens: int | None = None,
    finish_reason: str | None = None,
    has_close_boundary: bool = False,
) -> int | None:
    """Unconditional per-response ``thinking_length_tokens`` (token-only view of
    :func:`compute_thinking_length_info`, used by API usage fallback)."""
    return compute_thinking_length_info(
        raw_text,
        think_start_token=think_start_token,
        think_end_token=think_end_token,
        open_prefilled=open_prefilled,
        track_thinking_metrics=track_thinking_metrics,
        tokenizer=tokenizer,
        output_tokens=output_tokens,
        finish_reason=finish_reason,
        has_close_boundary=has_close_boundary,
    ).get("thinking_length_tokens")


def attach_length_info(requests, length_res) -> None:
    """Attach each per-response generation-info dict back onto its originating
    Instance (one entry per response, mirroring how ``resps`` are appended).
    ``length_res`` must already be in the original request order.
    """
    for req, info in zip(requests, length_res, strict=True):
        req.length_info.append(info)


def compute_thinking_format_info(
    generation: str,
    think_start_token: str | None = None,
    think_end_token: str | None = None,
    open_prefilled: bool = False,
) -> dict:
    """Whether a generation's reasoning (think) block is well-formed.

    Returns 0/1 flags for per-sample logging (aggregated to a per-task rate). Every check
    reads the **current turn only**, never the prompt/history, so a prior turn's leaked
    open cannot inflate the signal:

    - ``has_open`` — opened this turn: emitted in the generation, or injected by the
      template's generation prompt (``open_prefilled``, a per-model fact). Only emitted
      when an open token is known.
    - ``has_close`` — the model emitted the close token.
    - ``correct`` — open+close model: open and close present, open precedes the LAST
      close (the strip's boundary), and no re-open after the FIRST close (catches a stray
      second open, ``</think>...<think>...``). Close-only model (no open token known): it
      reduces to ``has_close``.

    All keys are prefixed ``thinking_format_``. ``correct`` is emitted whenever the close
    is known. Never raises.
    """
    info: dict = {}
    with contextlib.suppress(Exception):
        # The close must be emitted by the model -> search the generation only. Use the
        # LAST close as the boundary, matching the strip (which keeps text after it).
        gen_close = generation.rfind(think_end_token) if think_end_token else -1
        has_close = gen_close != -1
        if think_end_token:
            info["thinking_format_has_close"] = int(has_close)
        if think_start_token:
            # "Opened this turn" = the model emitted the open, or the template prefilled
            # it into the generation prompt. The rendered history is NOT consulted.
            gen_open = generation.find(think_start_token)
            has_open = open_prefilled or gen_open != -1
            info["thinking_format_has_open"] = int(has_open)
            if think_end_token:
                # open precedes close: a prefilled open is before the generation;
                # otherwise the open must occur in the generation before the close.
                open_before_close = open_prefilled or (0 <= gen_open < gen_close)
                # Re-opened after closing => malformed. Probe from the FIRST close so an
                # open sitting between two closes is still caught.
                first_close = generation.find(think_end_token)
                reopened = has_close and (
                    generation.find(
                        think_start_token, first_close + len(think_end_token)
                    )
                    != -1
                )
                info["thinking_format_correct"] = int(
                    has_open and has_close and open_before_close and not reopened
                )
        elif think_end_token:
            # Close-only model: well-formedness reduces to "did it close".
            info["thinking_format_correct"] = int(has_close)
    return info


def build_length_info(
    generation: str,
    *,
    token_ids: Sequence | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    finish_reason: str | None = None,
    think_start_token: str | None = None,
    think_end_token: str | None = None,
    tokenizer: Any = None,
    open_prefilled: bool = False,
    track_thinking_metrics: bool = False,
) -> dict:
    """Per-response length+format dict for the **string-close** generation paths.

    All length units (``words``, ``chars``, ``tokens``) share the same unconditional
    semantics: ``thinking_length_*`` covers closed thoughts (even if malformed),
    truncated mid-thought responses (full response length), and non-thinking responses
    (``0``). Shared by ``vllm``/``sglang``/``api`` and the ``hf`` string-close path;
    the ``hf`` int-token path builds the same dict inline because its close boundary is
    a token id, not a string — keep the two in sync.
    """
    fmt = (
        compute_thinking_format_info(
            generation,
            think_start_token=think_start_token,
            think_end_token=think_end_token,
            open_prefilled=open_prefilled,
        )
        if track_thinking_metrics
        else {}
    )
    info = compute_generation_length_info(
        generation,
        token_ids=token_ids,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        think_end_token=think_end_token,
        tokenizer=tokenizer,
        measure_thinking=False,
        # a thinking run only: otherwise no thinking_* keys at all
        include_thinking_text=track_thinking_metrics,
    )
    if track_thinking_metrics:
        info.update(
            compute_thinking_length_info(
                generation,
                think_start_token=think_start_token,
                think_end_token=think_end_token,
                open_prefilled=open_prefilled,
                track_thinking_metrics=track_thinking_metrics,
                tokenizer=tokenizer,
                output_tokens=info.get("response_length_tokens"),
                finish_reason=finish_reason,
            )
        )
    info.update(fmt)
    return info


def _detect_template_token(chat_template: str | None, var_name: str) -> str | None:
    """Extract the value of a Jinja ``<var_name> = '...'`` assignment from a chat
    template (last assignment wins), or None.
    """
    if not chat_template:
        return None
    matches = re.findall(rf"""\b{var_name}\s*=\s*['"]([^'"]+)['"]""", chat_template)
    return matches[-1] if matches else None


def template_declares_reasoning(chat_template: str | None) -> bool:
    """Whether a chat template declares reasoning tokens (``inner_token`` /
    ``outer_token``), i.e. the model is thinking-capable.

    Matches an assignment's *presence* (even an unquoted/variable value), so it is
    deliberately broader than ``detect_think_*_token``, which extracts only quoted
    literals. That gap is load-bearing: it lets :func:`resolve_think_tokens` fail loud on
    a template that declares reasoning but whose token value isn't a parseable literal.
    Do not "dedupe" the two — it would silence the guard.
    """
    if not chat_template:
        return False
    return re.search(r"\b(?:inner|outer)_token\s*=", chat_template) is not None


def detect_think_start_token(chat_template: str | None) -> str | None:
    """Derive the reasoning *open* token from a chat template's ``inner_token``
    declaration (e.g. ``<think>`` / ``<|inner_prefix|>``), or None. See
    :func:`detect_think_end_token` for the close counterpart.
    """
    return _detect_template_token(chat_template, "inner_token")


def detect_think_end_token(chat_template: str | None) -> str | None:
    """Derive the reasoning *close* token from a chat template's ``outer_token``
    declaration (e.g. ``</think>`` / ``<|inner_suffix|>``), or None. The close drives
    the strip; :func:`resolve_think_tokens` owns the default/fail-loud behaviour.
    """
    return _detect_template_token(chat_template, "outer_token")


def resolve_think_tokens(
    chat_template: str | None,
    autodetect: bool | None,
    think_start_token: str | None,
    think_end_token: str | None,
) -> tuple[str | None, str | None]:
    """Resolve the reasoning (open, close) string tokens.

    Caller-forced values always win. Auto-detection from the chat template is gated on
    ``autodetect``, which is **opt-in** (``autodetect_think_tokens``, default off): when it
    is falsy the template is not consulted at all, so an unconfigured run resolves no
    close and therefore gets no strip and no thinking metrics. ``enable_thinking`` plays
    no part — it is a chat-template argument only.

    The CLOSE is load-bearing: it drives the strip, the thinking span and ``has_close``.
    Fail loud when auto-detection is on and the template declares reasoning tokens but the
    close cannot be parsed as a literal — pass ``think_end_token=`` instead, or drop
    ``autodetect_think_tokens=true``. With detection off (the default) it never fires.

    A missing OPEN is non-fatal: it only costs ``has_open``, and ``correct`` degrades to
    ``has_close`` (close-only style), so it warns. An open *without* a close warns too —
    nothing can be stripped or measured. A template declaring no reasoning tokens is a
    no-op returning ``(None, None)``.
    """
    # Caller-forced values always win; consult the template only when autodetect is on.
    start = think_start_token
    end = think_end_token
    if autodetect:
        if start is None:
            start = detect_think_start_token(chat_template)
        if end is None:
            end = detect_think_end_token(chat_template)
        if template_declares_reasoning(chat_template):
            if end is None:
                raise ValueError(
                    "Reasoning-token auto-detection is on "
                    "(autodetect_think_tokens=true) and the chat template declares "
                    "reasoning tokens, but the reasoning close (think_end_token) could "
                    "not be auto-detected from the template. Pass think_end_token= "
                    "explicitly in --model_args, or turn detection off "
                    "(autodetect_think_tokens=false, the default)."
                )
            if start is None:
                warning_once(
                    eval_logger,
                    "The reasoning open token could not be auto-detected from the chat "
                    "template; the thinking-format has_open metric will not be tracked "
                    "(correct falls back to has_close, close-only style). Pass "
                    "think_start_token= in --model_args to track it.",
                )
    if start is not None and end is None:
        # An open alone is useless: the strip and every thinking metric key off the close.
        warning_once(
            eval_logger,
            "A reasoning open token is known but no close token is; the reasoning strip "
            "and the thinking-format/length metrics stay off (has_close and the thinking "
            "span are undefined without a close). Pass think_end_token= in --model_args.",
        )
    return start, end


def resolve_track_thinking_metrics(
    override: bool | None,
    think_end_token: str | int | None,
) -> bool:
    """Whether to record the ``thinking_format_*`` / ``thinking_length_*`` metrics.

    Derived from the CLOSE token alone: with ``override=None`` (default) track iff a close
    is known, whether explicitly passed or auto-detected. ``True``/``False`` force it on or
    off — e.g. off to drop the metrics (and their per-response cost) from a thinking run.

    The close may be a string or (on ``hf``) an integer token id. "Known" means *not None*
    and not the empty string — never a plain truthiness test, since ``0`` is a valid token
    id whose falsiness would otherwise silently disable tracking.

    The close is required either way: it defines ``has_close`` and the thinking span, so
    forcing ``True`` without one warns and returns False. A missing OPEN is fine — the
    format metric degrades to close-only (``correct == has_close``). ``response_length_*``
    is unaffected; it is always recorded. ``enable_thinking`` plays no part here: it is a
    chat-template argument only.
    """
    if think_end_token is None or think_end_token == "":
        if override:
            warning_once(
                eval_logger,
                "track_thinking_metrics=True but no reasoning close token is known; "
                "thinking metrics stay off. Pass think_end_token= in --model_args.",
            )
        return False
    if override is not None:
        return bool(override)
    return True


def detect_open_prefilled(render_fn, think_start_token: str | None) -> bool:
    """Whether the chat template injects the reasoning *open* into the generation prompt
    (a "prefill" template) rather than the model emitting its own.

    Probed once at init by rendering a trivial user-only chat through the backend's own
    ``apply_chat_template`` (so ``chat_template_args``/``enable_thinking`` apply): the
    demo content has no open token, so any occurrence comes from the template scaffold.
    Feeds ``compute_thinking_format_info(open_prefilled=...)`` so ``has_open`` means
    "opened this turn" for prefill and non-prefill models alike. Never raises — returns
    ``False`` on any failure (no chat template, no open token, render error).
    """
    if not think_start_token:
        return False
    with contextlib.suppress(Exception):
        rendered = render_fn(
            [{"role": "user", "content": "x"}], add_generation_prompt=True
        )
        return think_start_token in rendered
    return False


def has_bos_prefix(sequence: str, bos_str: str | Iterable[str] | None = None) -> bool:
    if bos_str is None:
        return False
    elif isinstance(bos_str, str):
        return sequence.startswith(bos_str)
    else:
        return any(sequence.startswith(x) for x in bos_str)


def _add_special_kwargs(add_special_tokens: bool | None, add_bos: bool | None = None):
    if add_special_tokens is not None:
        return {"add_special_tokens": add_special_tokens}
    if add_bos is not None:
        return {"add_special_tokens": add_bos}
    return {}
