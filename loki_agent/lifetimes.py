"""Completion of cleanup which still owns resources after caller cancellation."""

import asyncio
from collections.abc import Callable, Coroutine
from typing import Any, TypeVar


_Result = TypeVar("_Result")


def discard_reply(reply: asyncio.Future[_Result]) -> None:
    """Retire an unregistered reply slot, not a task that still needs joining.

    Credential IPC and stdio requests may leave before awaiting their reply.
    Cancel an empty slot; observe an already delivered error without raising it.
    """
    if not reply.cancel() and not reply.cancelled():
        reply.exception()


async def finish_cleanup(cleanup, *, preserve_failure=False):
    """Own and join cleanup, then propagate cancellation or its actual failure.

    Process creation/retirement and job-family shutdown must not abandon an
    unpublished child or a live observer when the caller is cancelled again.
    asyncio.shield alone only protects the child task: it still interrupts the
    caller before cleanup completes. Keep that one task owned through every
    cancellation, without a deadline or a second waiter against its resources.
    A coroutine becomes one owned task; an existing shared cleanup task is
    joined without replacing or cancelling it. This is for resource retirement,
    not a borrowed sampling/request operation whose lifetime belongs elsewhere.
    Failed-creation handlers use preserve_failure so another caller cancellation
    cannot replace their original error. Actual cleanup failure still propagates.
    """
    task = asyncio.ensure_future(cleanup)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
        result = task.result()
        if preserve_failure:
            return result
        raise


class OperationCancelled(Exception):
    """The operation's owner withdrew interest, not an asyncio task cancellation."""


async def wait_with_cancel(
        operation: Coroutine[Any, Any, _Result], timeout: float | None, cancel_check: Callable[[], bool],
) -> _Result:
    """Own one I/O operation until completion or abandonment.

    HTTP and stdio need the same cooperative cancellation gate. A caller may
    supply its existing phase budget; None never imposes a response deadline.
    Cancellation wins over simultaneous completion, so an operation acquiring
    a resource must publish it to its owner before returning, not in its result.
    """
    task = asyncio.create_task(operation)
    loop = asyncio.get_running_loop()
    deadline = None if timeout is None else loop.time() + timeout
    try:
        while not cancel_check():
            interval = 0.05
            if deadline is not None:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise asyncio.TimeoutError()
                interval = min(interval, remaining)
            done, _ = await asyncio.wait({task}, timeout=interval)
            if done:
                if cancel_check():
                    break
                return task.result()
        raise OperationCancelled()
    finally:
        if not task.done():
            task.cancel()
            await finish_cleanup(asyncio.gather(task, return_exceptions=True))
        elif not task.cancelled():
            task.exception()  # Cancellation can win after the operation has failed.
