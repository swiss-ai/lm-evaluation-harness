"""Reassembles an OpenAI-style streamed response (server-sent events) into the dict
the same request returns without streaming, so callers parse both alike."""

import json


class StreamError(RuntimeError):
    """The server reported an error mid-stream, or the stream ended early."""


class StreamAssembler:
    """Takes the response body in pieces of any size (``feed``), then ``result``."""

    def __init__(self) -> None:
        self._buffer = b""
        self._response: dict = {}
        self._choices: dict[int, dict] = {}
        self._done = False

    def feed(self, data: bytes) -> None:
        *lines, self._buffer = (self._buffer + data).split(b"\n")
        for line in lines:
            self._line(line)

    def _line(self, line: bytes) -> None:
        # anything else is a blank separator, a keep-alive comment or another field
        if not line.startswith(b"data:"):
            return
        data = line[len(b"data:") :].strip()
        if data == b"[DONE]":
            self._done = True
            return
        chunk = json.loads(data)
        if chunk.get("error") or chunk.get("object") == "error":
            raise StreamError(f"Error in the response stream: {chunk}")
        for key, value in chunk.items():
            if key != "choices" and value is not None:
                self._response[key] = value
        for choice in chunk.get("choices") or []:
            self._add_choice(choice)

    def _add_choice(self, part: dict) -> None:
        index = part.get("index", 0)
        choice = self._choices.setdefault(index, {"index": index})
        for key, value in part.items():
            if key == "delta":
                self._add_delta(choice.setdefault("message", {}), value or {})
            elif value is None:
                choice.setdefault(key, None)
            elif key in ("text", "token_ids"):
                # pieces; vLLM sends prompt_token_ids whole, in the first chunk
                choice[key] = value if choice.get(key) is None else choice[key] + value
            elif key != "index":
                choice[key] = value

    @staticmethod
    def _add_delta(message: dict, delta: dict) -> None:
        for key, value in delta.items():
            if value is None:
                continue
            if key in ("content", "reasoning", "reasoning_content"):
                message[key] = message.get(key, "") + value
            elif key == "tool_calls":
                calls = message.setdefault("tool_calls", [])
                for part in value:
                    index = part.get("index", 0)
                    while len(calls) <= index:
                        calls.append({"function": {"name": "", "arguments": ""}})
                    call = calls[index]
                    for field in ("id", "type"):
                        if part.get(field):
                            call[field] = part[field]
                    for field, piece in (part.get("function") or {}).items():
                        call["function"][field] += piece or ""
            else:
                message[key] = value

    def result(self) -> dict:
        self.feed(b"\n")  # a last line without its newline
        choices = [self._choices[i] for i in sorted(self._choices)]
        # a cut-off answer must be sent again, not scored
        if not (
            self._done and choices and all(c.get("finish_reason") for c in choices)
        ):
            raise StreamError("The response stream ended before the answer finished.")
        for choice in choices:
            if "message" in choice:
                choice["message"].setdefault("content", None)
        return {**self._response, "choices": choices}
