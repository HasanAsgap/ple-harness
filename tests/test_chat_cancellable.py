"""Unit tests for chat_cancellable (v0.2): the evaluator's cancel test
expects ``done`` within 10 s of the cancel frame, so a model call that
blocks for minutes must abort promptly.
"""
import asyncio
import time

import pytest
import pytest_asyncio

from src.llm_client import ChatResult, chat_cancellable
from taskbridge import Cancelled


class FakeBridge:
    def __init__(self, cancelled=False):
        self.cancelled = cancelled


class FakeLLM:
    def __init__(self, delay=0.0, error=None):
        self.model = "gemini-4-neon"
        self.delay = delay
        self.error = error

    async def chat(self, messages, tools=None, on_usage=None):
        if self.error is not None:
            raise self.error
        if self.delay:
            await asyncio.sleep(self.delay)
        return ChatResult(text="done", input_tokens=10, output_tokens=5)


@pytest.mark.asyncio
async def test_cancellable_chat_normal_completion():
    result = await chat_cancellable(FakeLLM(), FakeBridge(), [{"role": "user", "content": "hi"}])
    assert result.text == "done"


@pytest.mark.asyncio
async def test_cancellable_chat_without_bridge():
    result = await chat_cancellable(FakeLLM(), None, [{"role": "user", "content": "hi"}])
    assert result.text == "done"


@pytest.mark.asyncio
async def test_cancellable_chat_aborts_on_cancel():
    started = time.monotonic()
    with pytest.raises(Cancelled):
        await chat_cancellable(
            FakeLLM(delay=30.0), FakeBridge(cancelled=True),
            [{"role": "user", "content": "hi"}],
        )
    assert time.monotonic() - started < 2.0  # far inside the 10 s grace


@pytest.mark.asyncio
async def test_cancellable_chat_cancel_mid_flight():
    bridge = FakeBridge(cancelled=False)

    async def _cancel_soon():
        await asyncio.sleep(0.05)
        bridge.cancelled = True

    task = asyncio.ensure_future(_cancel_soon())
    started = time.monotonic()
    with pytest.raises(Cancelled):
        await chat_cancellable(
            FakeLLM(delay=30.0), bridge, [{"role": "user", "content": "hi"}]
        )
    assert time.monotonic() - started < 2.0
    await task


@pytest.mark.asyncio
async def test_cancellable_chat_propagates_model_error():
    with pytest.raises(ValueError, match="bad request"):
        await chat_cancellable(
            FakeLLM(error=ValueError("bad request")), FakeBridge(),
            [{"role": "user", "content": "hi"}],
        )
