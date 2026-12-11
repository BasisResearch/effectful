import collections.abc
import dataclasses
import typing

import litellm
import tenacity

from effectful.handlers.llm.harness.durability.transaction import (
    HistoryBuilder,
    transaction,
)
from effectful.handlers.llm.harness.hooks import (
    AssistantResult,
    Message,
    PromptInjectingInterpretation,
    ResultDecodingError,
    ToolCallDecodingError,
    ToolCallExecutionError,
    ToolResult,
    call_assistant,
    call_tool,
    completion,
)
from effectful.handlers.llm.harness.serialization import DecodedToolCall
from effectful.handlers.llm.types import Tool
from effectful.ops.semantics import fwd, handler
from effectful.ops.syntax import ObjectInterpretation, implements
from effectful.ops.types import Operation

EMPTY_REPLY_TOMBSTONE = (
    "[Prior attempt exhausted token budget before emitting a response; "
    "respond directly and concisely.]"
)
OVERSIZED_REPLY_TOMBSTONE = (
    "[Prior output truncated after exceeding the retry size limit; "
    "omitted so this retry stays concise.]"
)


@Operation.define
def compact_retry_(
    history: collections.abc.MutableSequence[Message],
    retry_start: int,
) -> None:
    """Compact failed retry attempts in ``history[retry_start:]`` in-place.

    `TenacityRetryer` performs this operation on its scratch buffer before each
    retry attempt, following the same in-place operation pattern as
    `~effectful.handlers.llm.harness.durability.transaction.compact_`. The
    default leaves `history` untouched; install `RetryCompactionHandler` (or a
    custom handler) to compact failed assistant turns before resending.
    """
    return


def _assistant_text(message: litellm.ChatCompletionAssistantMessage) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            text = block.get("text")
            if isinstance(text, str):
                parts.append(text)
        return "".join(parts)
    return ""


def _doubled_token_cap(base: int, failed_turns: int, max_retry_tokens: int) -> int:
    return max(base, min(max_retry_tokens, base * (2**failed_turns)))


class TenacityRetryer(PromptInjectingInterpretation):
    """A reply that cannot be decoded is not the end of the attempt. If your
    answer or a tool call comes back malformed -- wrong shape for the return
    type, a tool call whose arguments do not fit the signature -- you are shown
    the decoding error and asked again, with the failed reply and the error
    visible in the conversation. A malformed tool call is reported as that
    call's result; a malformed *answer* has no call to report against, so it
    comes back as a user message. That message is not a new question, and says
    so: it is the same call, asked again.

    That budget is finite — a handful of attempts, fixed by whoever configured
    this harness — after which the error is raised to the caller and the call
    fails. So a second attempt should not
    resubmit the first one with cosmetic edits. If the same shape has already
    been rejected once, the error is telling you the shape is wrong; change it.
    None of these attempts leave a trace once one succeeds, so you will not see
    the failed exchanges again in later turns.

    A tool that *raises* is different, and not a failure of this kind. The
    traceback comes back as that tool's result and the conversation continues
    normally, without consuming a retry. Read it as data about the call you
    made -- a wrong argument, a missing file -- and make the next call.
    """

    call_assistant_retryer: tenacity.Retrying

    @Operation.define
    @classmethod
    def retry_start(cls) -> int | None:
        """Index in the active retry buffer where failed attempts begin, or
        `None` outside a retry attempt."""
        return None

    def __init__(
        self,
        catch_tool_errors: type[BaseException]
        | tuple[type[BaseException], ...] = Exception,
        stop: tenacity.stop.stop_base = tenacity.stop_after_attempt(4),
        **kwargs,
    ):
        """Configure the retry policy.

        Args:
            catch_tool_errors: Exception type(s) to catch during tool execution.
                Can be a single exception class or a tuple of exception classes.
                Defaults to Exception (catches all exceptions).
            stop: tenacity stop condition for retrying `call_assistant`. Defaults
                to `tenacity.stop_after_attempt(4)`, which stops after 4 attempts.
            **kwargs: Additional keyword arguments forwarded to
                `tenacity.Retrying`.
        """
        self.catch_tool_errors = catch_tool_errors
        assert "retry" not in kwargs, "Cannot override retry logic of TenacityRetryer"
        assert "reraise" not in kwargs, (
            "Cannot override reraise logic of TenacityRetryer"
        )
        self.call_assistant_retryer = tenacity.Retrying(
            retry=tenacity.retry_if_exception_type(
                (ToolCallDecodingError, ResultDecodingError)
            ),
            reraise=True,
            stop=stop,
            **kwargs,
        )

    @implements(call_assistant)
    def call_assistant[T](
        self,
        messages: collections.abc.Sequence[Message],
        response_type: type[T],
        env: collections.abc.Mapping[str, typing.Any],
        tools: collections.abc.Set[Tool] = frozenset(),
    ) -> AssistantResult[T]:
        """Retry the request while the reply fails to decode.

        `ToolCallDecodingError` and `ResultDecodingError` are the retryable
        failures: both mean the model replied but the reply could not be turned
        into the requested type. Anything else propagates on the first raise.

        Each attempt re-reads `buffer`: the transaction makes it the ambient
        history for the duration, so `HistoryBuilder` appends the failed
        response and its error feedback there, and the next attempt sends them
        to the model. Before each retry attempt, `compact_retry_` runs on
        `buffer` at the boundary where failed attempts begin, so an installed
        handler such as `RetryCompactionHandler` can compact failed turns
        without touching prior conversation history. `write_back=False` then
        discards that scratch work, and only the response that finally
        succeeded joins the real history -- which is why the caller never sees
        the malformed attempts.
        """
        start = len(messages)
        with transaction(list(messages), write_back=False) as buffer:

            def _attempt() -> AssistantResult[T]:
                if len(buffer) > start:
                    compact_retry_(buffer, start)
                    with handler({TenacityRetryer.retry_start: lambda: start}):
                        return fwd(list(buffer), response_type, env, tools)
                with handler({TenacityRetryer.retry_start: lambda: None}):
                    return fwd(list(buffer), response_type, env, tools)

            result = self.call_assistant_retryer(_attempt)
        HistoryBuilder.append_message(result[0])
        return result

    @implements(call_tool)
    def call_tool[T](self, tool_call: DecodedToolCall[T]) -> ToolResult[T]:
        """Handle tool execution with runtime error capture.

        Runtime errors from tool execution are captured and returned as
        error messages to the LLM. Only exceptions matching `catch_tool_errors`
        are caught; others propagate up.

        A captured failure is reported as ``is_final=False``, and the error object
        itself is returned in place of a result, so an enclosing handler can see
        that the call failed and decline to finalize on it -- see
        `effectful.handlers.llm.harness.synthesis.body.FinalBodySynthesizer`. The
        completion loop therefore continues: the model sees the error message and
        gets another turn to retry.
        """
        try:
            return fwd(tool_call)
        except ToolCallExecutionError as e:
            if isinstance(e.original_error, self.catch_tool_errors):
                return (e.to_feedback_message(include_traceback=True), e, False)
            else:
                raise


@dataclasses.dataclass(frozen=True)
class RetryCompactionHandler(ObjectInterpretation):
    """Compact failed retry turns and adapt sampling parameters on retries.

    Handles `compact_retry_` to keep `TenacityRetryer`'s scratch history small
    between failed attempts, and intercepts `completion` to give retries room
    to recover:

    - Strips ``reasoning_content`` from failed assistant turns so reasoning
      traces are not re-sent on retries.
    - Replaces empty assistant replies (for example, reasoning token-budget
      exhaustion before an answer is emitted) with `EMPTY_REPLY_TOMBSTONE` and
      doubles ``max_tokens`` (or ``max_completion_tokens`` when set without
      ``max_tokens``) up to ``max_retry_tokens``.
    - Replaces oversized assistant replies longer than ``max_assistant_chars``
      (for example, repetition loops) with `OVERSIZED_REPLY_TOMBSTONE`.
    - Preserves assistant turns containing ``tool_calls`` (aside from stripping
      ``reasoning_content``) so tool-call history invariants remain valid.
    - Escalates ``frequency_penalty`` on retries up to
      ``max_frequency_penalty`` when the request does not already set one and
      ``retry_frequency_penalty > 0``.

    Install outside `~effectful.handlers.llm.harness.harness` (or
    `~effectful.handlers.llm.harness.provision.litellm.LiteLLMConfigurer`) so
    configured ``max_tokens``, ``max_completion_tokens``, and
    ``frequency_penalty`` values are merged before retry adaptation runs::

        with (
            handler(RetryCompactionHandler()),
            handler(harness(model="...", max_tokens=2048)),
        ):
            ...

    Args:
        max_assistant_chars: Maximum character length kept for a failed
            non-tool-call assistant reply before replacing it with a tombstone.
        retry_frequency_penalty: Per-retry ``frequency_penalty`` increment
            added when the request does not already specify one. Set to ``0.0``
            to disable penalty injection.
        max_frequency_penalty: Upper bound on injected ``frequency_penalty``.
        max_retry_tokens: Upper bound on doubled retry token limits. Existing
            caller limits above this cap are never reduced.
        base_max_tokens: Fallback base token limit used when doubling after an
            empty reply if the request specifies neither ``max_tokens`` nor
            ``max_completion_tokens``.
    """

    max_assistant_chars: int = 600
    retry_frequency_penalty: float = 0.35
    max_frequency_penalty: float = 0.8
    max_retry_tokens: int = 8192
    base_max_tokens: int = 2048

    def __post_init__(self) -> None:
        if self.max_assistant_chars < 1:
            raise ValueError(
                f"max_assistant_chars must be >= 1, got {self.max_assistant_chars}"
            )
        if self.retry_frequency_penalty < 0:
            raise ValueError(
                "retry_frequency_penalty must be >= 0, "
                f"got {self.retry_frequency_penalty}"
            )
        if self.max_frequency_penalty < 0:
            raise ValueError(
                f"max_frequency_penalty must be >= 0, got {self.max_frequency_penalty}"
            )
        if self.max_retry_tokens < 1:
            raise ValueError(
                f"max_retry_tokens must be >= 1, got {self.max_retry_tokens}"
            )
        if self.base_max_tokens < 1:
            raise ValueError(
                f"base_max_tokens must be >= 1, got {self.base_max_tokens}"
            )

    def _compact_assistant_message(
        self,
        message: litellm.ChatCompletionAssistantMessage,
    ) -> litellm.ChatCompletionAssistantMessage:
        cleaned = message.copy()
        cleaned.pop("reasoning_content", None)
        if cleaned.get("tool_calls"):
            return cleaned
        text = _assistant_text(cleaned)
        if text in (EMPTY_REPLY_TOMBSTONE, OVERSIZED_REPLY_TOMBSTONE):
            return cleaned
        if not text.strip():
            cleaned["content"] = EMPTY_REPLY_TOMBSTONE
            return cleaned
        if len(text) > self.max_assistant_chars:
            cleaned["content"] = OVERSIZED_REPLY_TOMBSTONE
            return cleaned
        return cleaned

    @implements(compact_retry_)
    def compact_retry_(
        self,
        history: collections.abc.MutableSequence[Message],
        retry_start: int,
    ) -> None:
        for index in range(retry_start, len(history)):
            message = history[index]
            if message["role"] == "assistant":
                history[index] = self._compact_assistant_message(message)

    @implements(completion)
    def completion(self, *args, **kwargs):
        match TenacityRetryer.retry_start(), kwargs.get("messages"):
            case (int() as start, collections.abc.Sequence() as messages) if messages:
                pass
            case _:
                return fwd(*args, **kwargs)

        failed_turns = 0
        saw_empty = False
        for message in messages[start:]:
            if message["role"] != "assistant" or message.get("tool_calls"):
                continue
            failed_turns += 1
            text = _assistant_text(message)
            if not text.strip() or text == EMPTY_REPLY_TOMBSTONE:
                saw_empty = True

        if failed_turns == 0:
            return fwd(*args, **kwargs)

        adapted = dict(kwargs)
        if saw_empty:
            match adapted.get("max_tokens"), adapted.get("max_completion_tokens"):
                case (int() as cap, _):
                    adapted["max_tokens"] = _doubled_token_cap(
                        cap, failed_turns, self.max_retry_tokens
                    )
                case (_, int() as cap):
                    adapted["max_completion_tokens"] = _doubled_token_cap(
                        cap, failed_turns, self.max_retry_tokens
                    )
                case _:
                    adapted["max_tokens"] = min(
                        self.max_retry_tokens, self.base_max_tokens * (2**failed_turns)
                    )

        if self.retry_frequency_penalty > 0:
            match adapted.get("frequency_penalty"):
                case int() | float():
                    pass
                case _:
                    adapted["frequency_penalty"] = min(
                        self.max_frequency_penalty,
                        round(self.retry_frequency_penalty * failed_turns, 2),
                    )

        return fwd(*args, **adapted)
