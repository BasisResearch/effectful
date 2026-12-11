import contextlib
import dataclasses
import json

import litellm
import pytest
import tenacity
from litellm.files.main import ModelResponse

from effectful.handlers.llm import Agent, Skill, Tool
from effectful.handlers.llm.harness.durability.retrying import (
    EMPTY_REPLY_TOMBSTONE,
    OVERSIZED_REPLY_TOMBSTONE,
    RetryCompactionHandler,
    TenacityRetryer,
    compact_retry_,
)
from effectful.handlers.llm.harness.durability.transaction import (
    CompactionScope,
    HistoryBuilder,
    compact_,
)
from effectful.handlers.llm.harness.execution.builtin import BuiltinExecutor
from effectful.handlers.llm.harness.hooks import AgentLoop, Message, completion
from effectful.handlers.llm.harness.legibility.lexical import LexicalToolExtractor
from effectful.handlers.llm.harness.provision.litellm import LiteLLMConfigurer
from effectful.handlers.llm.harness.synthesis.snippet import StatefulReplSynthesizer
from effectful.ops.semantics import handler
from effectful.ops.syntax import ObjectInterpretation, implements

from .conftest import make_text_response, make_tool_call_response


@dataclasses.dataclass
class _CapturedRequest:
    messages: list[Message]
    max_tokens: int | None
    max_completion_tokens: int | None
    frequency_penalty: float | None


class _RecordingCompletionHandler(ObjectInterpretation):
    def __init__(self, responses: list[ModelResponse]):
        self.responses: list[ModelResponse] = responses
        self.requests: list[_CapturedRequest] = []

    @implements(completion)
    def _completion(self, messages=None, **kwargs):
        self.requests.append(
            _CapturedRequest(
                messages=list(messages) if messages else [],
                max_tokens=kwargs.get("max_tokens"),
                max_completion_tokens=kwargs.get("max_completion_tokens"),
                frequency_penalty=kwargs.get("frequency_penalty"),
            )
        )
        index = min(len(self.requests) - 1, len(self.responses) - 1)
        return self.responses[index]


def _make_reasoning_response(
    content: str | None,
    reasoning_content: str | None = None,
) -> ModelResponse:
    message: dict[str, str | None] = {"role": "assistant", "content": content}
    if isinstance(reasoning_content, str):
        message["reasoning_content"] = reasoning_content
    return ModelResponse(
        id="test",
        choices=[{"index": 0, "message": message, "finish_reason": "stop"}],
        model="test-model",
    )


def _make_reasoning_tool_call_response(
    tool_name: str,
    tool_args: str,
    reasoning_content: str,
    tool_call_id: str = "call_1",
) -> ModelResponse:
    return ModelResponse(
        id="test",
        choices=[
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "reasoning_content": reasoning_content,
                    "tool_calls": [
                        {
                            "id": tool_call_id,
                            "type": "function",
                            "function": {"name": tool_name, "arguments": tool_args},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        model="test-model",
    )


def _retry_stack(
    recorder: _RecordingCompletionHandler,
    retry_compaction: RetryCompactionHandler,
    *,
    attempts: int = 4,
    compaction_inside_configurer: bool = False,
    with_repl: bool = False,
    **configurer_kwargs,
) -> contextlib.ExitStack:
    stack = contextlib.ExitStack()
    stack.enter_context(handler(AgentLoop()))
    stack.enter_context(handler(LexicalToolExtractor(json_only=True)))
    stack.enter_context(handler(recorder))
    if not compaction_inside_configurer:
        stack.enter_context(handler(retry_compaction))
    stack.enter_context(handler(LiteLLMConfigurer(model="test", **configurer_kwargs)))
    if compaction_inside_configurer:
        stack.enter_context(handler(retry_compaction))
    stack.enter_context(handler(HistoryBuilder()))
    if with_repl:
        stack.enter_context(handler(BuiltinExecutor()))
        stack.enter_context(handler(StatefulReplSynthesizer()))
    stack.enter_context(
        handler(TenacityRetryer(stop=tenacity.stop_after_attempt(attempts)))
    )
    return stack


@dataclasses.dataclass
class _NumberAgent(Agent):
    @Skill.define
    def answer_text(self, prompt: str) -> str:
        """Answer {prompt}."""

    @Skill.define
    def answer_int(self, prompt: str) -> int:
        """Return an integer for {prompt}."""


def test_attempt_one_passes_through_without_mutating_prior_agent_turns():
    long_first_reply = "A" * 1000
    recorder = _RecordingCompletionHandler(
        [
            make_text_response(long_first_reply),
            make_text_response(json.dumps({"value": 7})),
        ]
    )
    agent = _NumberAgent()
    with _retry_stack(
        recorder,
        RetryCompactionHandler(max_assistant_chars=100),
        max_tokens=512,
    ):
        assert agent.answer_text("first") == long_first_reply
        assert agent.answer_int("second") == 7

    assert [req.max_tokens for req in recorder.requests] == [512, 512]
    assert [req.frequency_penalty for req in recorder.requests] == [None, None]
    assistant_turns = [
        m for m in recorder.requests[1].messages if m["role"] == "assistant"
    ]
    assert len(assistant_turns) == 1
    assert assistant_turns[0].get("content") == long_first_reply


def test_empty_reply_tombstones_strips_reasoning_and_doubles_max_tokens():
    @Skill.define
    def pick() -> int:
        """Pick an integer."""

    recorder = _RecordingCompletionHandler(
        [
            _make_reasoning_response(None, reasoning_content="thinking " * 200),
            _make_reasoning_response("", reasoning_content=None),
            _make_reasoning_response("   ", reasoning_content="more thinking"),
            make_text_response(json.dumps({"value": 42})),
        ]
    )
    with _retry_stack(
        recorder,
        RetryCompactionHandler(
            retry_frequency_penalty=0.35,
            max_frequency_penalty=0.8,
            max_retry_tokens=4096,
        ),
        attempts=4,
        max_tokens=1024,
    ):
        assert pick() == 42

    assert [req.max_tokens for req in recorder.requests] == [1024, 2048, 4096, 4096]
    assert [req.frequency_penalty for req in recorder.requests] == [
        None,
        0.35,
        0.7,
        0.8,
    ]
    final_assistants = [
        m for m in recorder.requests[3].messages if m["role"] == "assistant"
    ]
    assert len(final_assistants) == 3
    for message in final_assistants:
        assert message.get("content") == EMPTY_REPLY_TOMBSTONE
        assert "reasoning_content" not in message


def test_empty_reply_never_shrinks_caller_max_tokens():
    @Skill.define
    def pick() -> int:
        """Pick an integer."""

    recorder = _RecordingCompletionHandler(
        [
            _make_reasoning_response("", reasoning_content=None),
            make_text_response(json.dumps({"value": 5})),
        ]
    )
    with _retry_stack(
        recorder,
        RetryCompactionHandler(max_retry_tokens=4096),
        max_tokens=16384,
    ):
        assert pick() == 5

    assert [req.max_tokens for req in recorder.requests] == [16384, 16384]


def test_empty_reply_doubles_max_completion_tokens_when_max_tokens_absent():
    @Skill.define
    def pick() -> int:
        """Pick an integer."""

    recorder = _RecordingCompletionHandler(
        [
            _make_reasoning_response(None, reasoning_content="deep thoughts"),
            make_text_response(json.dumps({"value": 9})),
        ]
    )
    with _retry_stack(
        recorder,
        RetryCompactionHandler(max_retry_tokens=8192),
        max_completion_tokens=1500,
    ):
        assert pick() == 9

    assert [req.max_tokens for req in recorder.requests] == [None, None]
    assert [req.max_completion_tokens for req in recorder.requests] == [1500, 3000]


def test_empty_reply_uses_base_max_tokens_when_no_cap_configured():
    @Skill.define
    def pick() -> int:
        """Pick an integer."""

    recorder = _RecordingCompletionHandler(
        [
            _make_reasoning_response("", reasoning_content=None),
            make_text_response(json.dumps({"value": 3})),
        ]
    )
    with _retry_stack(
        recorder,
        RetryCompactionHandler(base_max_tokens=1000, max_retry_tokens=8192),
    ):
        assert pick() == 3

    assert [req.max_tokens for req in recorder.requests] == [None, 2000]


def test_oversized_reply_tombstones_while_short_failed_reply_is_preserved():
    @Skill.define
    def pick() -> int:
        """Pick an integer."""

    short_bad = '{"value": "not-an-int"}'
    looping_bad = "repeat " * 200
    recorder = _RecordingCompletionHandler(
        [
            _make_reasoning_response(short_bad, reasoning_content="short trace"),
            _make_reasoning_response(looping_bad, reasoning_content="loop trace"),
            make_text_response(json.dumps({"value": 11})),
        ]
    )
    with _retry_stack(
        recorder,
        RetryCompactionHandler(max_assistant_chars=120),
        max_tokens=1024,
    ):
        assert pick() == 11

    assert [req.max_tokens for req in recorder.requests] == [1024, 1024, 1024]
    retry_assistants = [
        m for m in recorder.requests[2].messages if m["role"] == "assistant"
    ]
    assert len(retry_assistants) == 2
    assert retry_assistants[0].get("content") == short_bad
    assert "reasoning_content" not in retry_assistants[0]
    assert retry_assistants[1].get("content") == OVERSIZED_REPLY_TOMBSTONE
    assert "reasoning_content" not in retry_assistants[1]


def test_empty_tombstone_is_idempotent_when_max_assistant_chars_is_small():
    @Skill.define
    def pick() -> int:
        """Pick an integer."""

    recorder = _RecordingCompletionHandler(
        [
            _make_reasoning_response(None, reasoning_content="thinking"),
            _make_reasoning_response("not json", reasoning_content=None),
            make_text_response(json.dumps({"value": 1})),
        ]
    )
    with _retry_stack(
        recorder,
        RetryCompactionHandler(max_assistant_chars=20, max_retry_tokens=8192),
        max_tokens=1024,
    ):
        assert pick() == 1

    assert [req.max_tokens for req in recorder.requests] == [1024, 2048, 4096]
    final_assistants = [
        m for m in recorder.requests[2].messages if m["role"] == "assistant"
    ]
    assert final_assistants[0].get("content") == EMPTY_REPLY_TOMBSTONE
    assert final_assistants[1].get("content") == "not json"


def test_preserves_tool_call_turns_and_strips_their_reasoning_content():
    @Tool.define
    def double(n: int) -> int:
        """Double n."""
        return n * 2

    @Skill.define
    def compute() -> int:
        """Use double to compute an integer."""

    recorder = _RecordingCompletionHandler(
        [
            _make_reasoning_tool_call_response(
                "double",
                json.dumps({"n": "not-an-int"}),
                reasoning_content="bad tool trace",
            ),
            make_tool_call_response("double", json.dumps({"n": 21})),
            make_text_response(json.dumps({"value": 42})),
        ]
    )
    with _retry_stack(
        recorder,
        RetryCompactionHandler(),
        max_tokens=1024,
    ):
        assert compute() == 42

    assert [req.max_tokens for req in recorder.requests] == [1024, 1024, 1024]
    assert [req.frequency_penalty for req in recorder.requests] == [None, None, None]
    retry_assistants = [
        m for m in recorder.requests[1].messages if m["role"] == "assistant"
    ]
    assert len(retry_assistants) == 1
    assert retry_assistants[0].get("tool_calls")
    assert retry_assistants[0].get("content") != EMPTY_REPLY_TOMBSTONE
    assert "reasoning_content" not in retry_assistants[0]


def test_respects_caller_frequency_penalty_and_zero_increment():
    @Skill.define
    def pick() -> int:
        """Pick an integer."""

    recorder_explicit = _RecordingCompletionHandler(
        [
            make_text_response("bad"),
            make_text_response(json.dumps({"value": 1})),
        ]
    )
    with _retry_stack(
        recorder_explicit,
        RetryCompactionHandler(retry_frequency_penalty=0.35),
        frequency_penalty=0.0,
    ):
        assert pick() == 1
    assert [req.frequency_penalty for req in recorder_explicit.requests] == [0.0, 0.0]

    recorder_disabled = _RecordingCompletionHandler(
        [
            make_text_response("bad"),
            make_text_response(json.dumps({"value": 2})),
        ]
    )
    with _retry_stack(
        recorder_disabled,
        RetryCompactionHandler(retry_frequency_penalty=0.0),
    ):
        assert pick() == 2
    assert [req.frequency_penalty for req in recorder_disabled.requests] == [None, None]


def test_works_when_installed_inside_litellm_configurer():
    @Skill.define
    def pick() -> int:
        """Pick an integer."""

    recorder = _RecordingCompletionHandler(
        [
            _make_reasoning_response("", reasoning_content=None),
            make_text_response(json.dumps({"value": 8})),
        ]
    )
    with _retry_stack(
        recorder,
        RetryCompactionHandler(base_max_tokens=1024, max_retry_tokens=4096),
        compaction_inside_configurer=True,
    ):
        assert pick() == 8

    assert [req.max_tokens for req in recorder.requests] == [None, 2048]
    assert [req.frequency_penalty for req in recorder.requests] == [None, 0.35]


def test_compact_retry_operation_can_be_overridden_independently():
    @Skill.define
    def pick() -> int:
        """Pick an integer."""

    looping_bad = "loop " * 200
    recorder = _RecordingCompletionHandler(
        [
            make_text_response(looping_bad),
            make_text_response(json.dumps({"value": 6})),
        ]
    )
    seen_boundaries: list[int] = []

    def decline(history, retry_start):
        seen_boundaries.append(retry_start)

    with (
        _retry_stack(recorder, RetryCompactionHandler(max_assistant_chars=50)),
        handler({compact_retry_: decline}),
    ):
        assert pick() == 6

    assert len(seen_boundaries) == 1
    retry_assistants = [
        m for m in recorder.requests[1].messages if m["role"] == "assistant"
    ]
    assert retry_assistants[0].get("content") == looping_bad
    assert recorder.requests[1].frequency_penalty == 0.35


@pytest.mark.parametrize("decline_tool_compaction", [False, True])
def test_composes_with_tool_compact_operation(decline_tool_compaction: bool):
    long_first_reply = "FIRST-" + ("x" * 300)
    looping_bad = "LOOP-" + ("y" * 300)
    recorder = _RecordingCompletionHandler(
        [
            make_text_response(long_first_reply),
            make_tool_call_response(
                "exec_code",
                json.dumps(
                    {
                        "code": "print('note')",
                        "compact": CompactionScope.CONVERSATION,
                    }
                ),
            ),
            make_text_response(looping_bad),
            make_text_response(json.dumps({"value": 99})),
        ]
    )
    agent = _NumberAgent()
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            _retry_stack(
                recorder,
                RetryCompactionHandler(max_assistant_chars=100),
                with_repl=True,
                max_tokens=1024,
            )
        )
        if decline_tool_compaction:
            stack.enter_context(
                handler({compact_: lambda history, tool_call_id, scope: None})
            )
        assert agent.answer_text("call-1") == long_first_reply
        assert agent.answer_int("call-2") == 99

    retry_messages = recorder.requests[3].messages
    retry_assistants = [m for m in retry_messages if m["role"] == "assistant"]
    assert retry_assistants[-1].get("content") == OVERSIZED_REPLY_TOMBSTONE
    assert recorder.requests[3].frequency_penalty == 0.35
    if decline_tool_compaction:
        assert retry_assistants[0].get("content") == long_first_reply
    else:
        assert all(m.get("content") != long_first_reply for m in retry_assistants)


def test_compact_retry_handles_block_content_messages():
    history: list[Message] = [
        litellm.ChatCompletionUserMessage(role="user", content="question"),
        litellm.ChatCompletionAssistantMessage(
            role="assistant",
            content=[{"type": "text", "text": "x" * 200}],
            reasoning_content="hidden trace",
        ),
    ]
    with handler(RetryCompactionHandler(max_assistant_chars=50)):
        compact_retry_(history, 1)

    assert history[1]["role"] == "assistant"
    assert history[1].get("content") == OVERSIZED_REPLY_TOMBSTONE
    assert "reasoning_content" not in history[1]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_assistant_chars": 0},
        {"retry_frequency_penalty": -0.1},
        {"max_frequency_penalty": -0.1},
        {"max_retry_tokens": 0},
        {"base_max_tokens": 0},
    ],
)
def test_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        RetryCompactionHandler(**kwargs)
