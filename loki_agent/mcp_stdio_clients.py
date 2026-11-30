"""Conversation-owned, initialized MCP over a restricted local process.

Jobs can't own this exchange: their stdin is closed, and their output files
are not an RPC channel. Use the same restricted launcher but own three pipes
and the native stop handle here (POSIX process group or Windows Job Object).
The child receives no owner channel, credential capability or ambient environment.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import subprocess
import sys
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from typing import Any, TypeVar

from . import host_process, mcp_messages, mcp_profiles, streams
from .lifetimes import OperationCancelled, discard_reply, finish_cleanup, wait_with_cancel
from .mcp_messages import McpCancelled, McpError


# Common native subprocess reader limit. This is a record cap, not a timeout.
_MAX_LINE_BYTES = 64 * 1024
_Result = TypeVar("_Result")


def _record(message: dict[str, object]) -> bytes:
    return mcp_messages.encode(message, _MAX_LINE_BYTES) + b"\n"


def _environment():
    # Windows needs its own system directory for native loader/SxS support;
    # don't copy a whole environment to obtain that one non-secret setting.
    if sys.platform == "win32" and "SystemRoot" in os.environ:
        return {"SystemRoot": os.environ["SystemRoot"]}
    return {}


@dataclass(frozen=True)
class _PendingRequest:
    # The reader delivers to the request that owns this ID and future.
    request_id: int
    response: asyncio.Future[dict[str, object]]


class McpStdioClient:
    uses_parameter_headers = False

    def __init__(self, profile: mcp_profiles.McpStdioProfile, create_exec, *, report_cleanup_failure: Callable[[str], None] | None = None):
        self.profile = profile
        self._create_exec = create_exec
        self._report_cleanup_failure = report_cleanup_failure
        self._process = None
        self._observers: list[asyncio.Task[None]] = []
        self._retirement: asyncio.Task[None] | None = None
        self._pending: _PendingRequest | None = None
        self._deferred_replies: list[bytes] | None = None
        self._next_id = 0
        self._initialized = False
        self._closed = False

    @property
    def closed(self) -> bool:
        # Exit revokes new calls, but doesn't revoke a reply already written
        # to stdout. Only the reply reader (or explicit close) ends that call.
        process = self._process
        return self._closed or (process is not None and process.returncode is not None)

    def close(self, error: McpError | None = None) -> None:
        """Revoke synchronously, including during a tentative startup."""
        if not self._closed:
            self._closed = True
            pending = self._pending
            if pending is not None and not pending.response.done():
                pending.response.set_exception(error or McpError("MCP stdio server disconnected"))
            for task in self._observers:
                if task is not asyncio.current_task():
                    task.cancel()
        self._start_retirement()

    def _start_retirement(self, replies: asyncio.Task[None] | None = None) -> None:
        process = self._process
        if process is not None and self._retirement is None:
            retirement = asyncio.create_task(self._retire(process, replies), name="MCP stdio retirement")
            self._retirement = retirement
            retirement.add_done_callback(lambda task: task.exception() if not task.cancelled() else None)

    @property
    def retired(self) -> bool:
        """No published process remains for the connection owner to stop."""
        return self._process is None

    def _notify_cleanup_failure(self) -> None:
        if self._report_cleanup_failure is not None:
            with contextlib.suppress(OSError):
                self._report_cleanup_failure(self.profile.server_id)

    async def aclose(self) -> None:
        self.close()
        retirement = self._retirement
        if retirement is not None:
            try:
                await finish_cleanup(retirement)
            except (OSError, RuntimeError):
                # This caller observes the failed attempt. If a Windows Job
                # handle remains, another disconnect may retry that same job.
                if self._retirement is retirement:
                    self._retirement = None
                raise McpError("Could not finish closing the MCP stdio server") from None

    async def _retire(self, process, replies: asyncio.Task[None] | None) -> None:
        try:
            if sys.platform != "win32":
                # The guardian, not the runtime, owns POSIX group signalling.
                self.close()
                try:
                    await process.aclose()
                finally:
                    self._process = None
                return

            try:
                host_process.signal_group(process, None, host_process.FORCE)
            except ProcessLookupError:
                pass  # A job already empty needs no stop.
            except (OSError, RuntimeError):
                # Retire local I/O, not the native owner, and don't wait for
                # processes we have no evidence were stopped.
                process.close_pipes()
                raise
            if replies is not None:
                # On leader exit stop the job first, then let stdout read
                # through EOF. Explicit close cancels that same reader.
                await asyncio.gather(replies, return_exceptions=True)
            self.close()
            process.close_pipes()
            await process.wait()  # Reap before aclose can try another stop.
            await process.aclose()
            while host_process.group_exists(process, None):
                await asyncio.sleep(0.05)
            try:
                host_process.release_group(process)
            finally:
                self._process = None
        finally:
            self.close()
            await asyncio.gather(*self._observers, return_exceptions=True)

    async def _wait(self, operation: Coroutine[Any, Any, _Result], cancel_check: Callable[[], bool]) -> _Result:
        try:
            return await wait_with_cancel(operation, None, cancel_check)
        except OperationCancelled:
            self.close()
            raise McpCancelled("MCP stdio operation cancelled; reconnect before using this server again") from None
        except asyncio.CancelledError:
            self.close()
            raise

    async def _launch(self, cancel_check):
        def admitted():
            if self.closed or cancel_check():
                raise McpCancelled("MCP stdio connection cancelled")

        async def acquire():
            # Acquire before returning across a cancellation race. A pending
            # native start that never returns is retired by the launcher.
            try:
                process = await self._create_exec(
                    *self.profile.argv, cwd=self.profile.cwd, env=_environment(), close_fds=True,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    owning=False, owned_group=True, before_resume=admitted, **host_process.spawn_kwargs(),
                )
            except host_process.GroupRetirementError:
                # The cancellation gate can discard the launch result, but a
                # failed rollback is a separate terminal diagnostic.
                self._notify_cleanup_failure()
                raise
            self._process = process
            admitted()

        try:
            await self._wait(acquire(), lambda: self.closed or cancel_check())
        except (OSError, ValueError):
            raise McpError("Could not start the approved MCP stdio program") from None
        process = self._process
        if process is None:
            raise McpError("MCP stdio server has not started")
        stdin, stdout, stderr = process.stdin, process.stdout, process.stderr
        if stdin is None or stdout is None or stderr is None:
            self.close()
            raise McpError("MCP stdio server pipes are unavailable")
        # Observers borrow the handles actually acquired by this launch, not
        # the optional startup slot used to publish ownership to cancellation.
        replies = asyncio.create_task(self._read_stdout(stdout, stdin), name="MCP stdio replies")
        self._observers = [replies, asyncio.create_task(self._drain_stderr(stderr), name="MCP stdio stderr")]
        if sys.platform == "win32":
            # POSIX guardian exit already stops its group and finishes stdout.
            self._observers.append(asyncio.create_task(self._watch_exit(process, replies), name="MCP stdio exit"))

    async def _send(self, record: bytes, *, request: _PendingRequest | None = None) -> None:
        process = self._process
        if self.closed or process is None:
            raise McpError("MCP stdio server is disconnected")
        stdin = process.stdin
        if stdin is None:
            raise McpError("MCP stdio server input is unavailable")
        # Bound earlier reverse writes before publishing another request ID.
        await stdin.drain()
        if self.closed:
            raise McpError("MCP stdio server is disconnected")
        if request is not None:
            # Another caller could submit while we were waiting for writable
            # input. Publish the reply slot here, alongside the actual write.
            if self._pending is not None:
                raise McpError("MCP stdio server already has a pending request")
            self._pending = request
        # Later reverse writes cannot share this frame's delivery receipt.
        # The reader can still run and queue bounded replies without waiting
        # for stdin (a real server can be blocked while writing stdout).
        deferred: list[bytes] = []
        self._deferred_replies = deferred
        try:
            await stdin.write_record(record)
        finally:
            self._deferred_replies = None
        for reply in deferred:
            self._send_reverse(stdin, reply)

    def _send_reverse(self, stdin: streams.PipeWriter, record: bytes) -> None:
        if self.closed or stdin.is_closing():
            return
        deferred = self._deferred_replies
        if deferred is not None:
            deferred.append(record)
        else:
            # Loss of a later reverse write cannot invalidate the RPC's
            # already confirmed delivery. Its stdout reply still owns it.
            with contextlib.suppress(OSError):
                stdin.write(record)

    async def _watch_exit(self, process, replies: asyncio.Task[None]) -> None:
        try:
            await process.wait()
        except (OSError, RuntimeError):
            self.close(McpError("Could not observe MCP stdio server exit"))
        else:
            self._start_retirement(replies)

    async def _drain_stderr(self, stderr: streams.BufferedReader) -> None:
        try:
            while await stderr.read(8192):
                # Child diagnostics are not model data or terminal controls.
                pass
        except OSError:
            pass  # Loss of diagnostics cannot discard a valid stdout reply.

    async def _read_stdout(self, stdout: streams.BufferedReader, stdin: streams.PipeWriter) -> None:
        count = 0
        try:
            while not self._closed:
                line = await stdout.readline()
                if not line:
                    raise McpError("MCP stdio server closed its output")
                if not line.endswith(b"\n") or len(line) > _MAX_LINE_BYTES + 1:
                    raise McpError("MCP stdio server returned an invalid record")
                count += 1
                if count > mcp_messages.MAX_MESSAGES:
                    raise McpError("MCP stdio server sent too many messages without a reply")
                message = mcp_messages.decode(line)
                if "method" in message:
                    reply = mcp_messages.reverse_reply(message, initialized=self._initialized)
                    if reply is not None:
                        self._send_reverse(stdin, _record(reply))
                    continue
                pending = self._pending
                if (pending is None or pending.response.done()
                        or type(message.get("id")) is not int or message["id"] != pending.request_id):
                    raise McpError("MCP stdio reply does not match the request")
                pending.response.set_result(message)
                count = 0
        except McpError as error:
            self.close(error)
        except (OSError, ValueError):
            self.close(McpError("Could not read a complete MCP stdio record"))

    async def _call(self, method: str, params: dict[str, object], cancel_check) -> dict[str, object]:
        if self.closed or cancel_check():
            raise McpCancelled("MCP stdio operation cancelled")
        if self._pending is not None:
            raise McpError("MCP stdio server already has a pending request")
        self._next_id += 1
        number = self._next_id
        frame = _record({"jsonrpc": "2.0", "id": number, "method": method, "params": params})
        pending = _PendingRequest(number, asyncio.get_running_loop().create_future())

        async def exchange() -> dict[str, object]:
            try:
                await self._send(frame, request=pending)
            except OSError:
                # A matching reply is also proof of delivery if stdout wins
                # over the asynchronous write/close notification.
                if not pending.response.done():
                    raise
            return await pending.response

        try:
            result = await self._wait(exchange(), cancel_check)
        except OSError:
            self.close()
            raise McpError("MCP stdio write failed; the request was not repeated") from None
        finally:
            if self._pending is pending:
                self._pending = None
            discard_reply(pending.response)
        return mcp_messages.reply_result(result, pending.request_id)

    async def discover(self, cancel_check):
        await self._launch(cancel_check)
        result = await self._call("initialize", mcp_messages.initialization_params(), cancel_check)
        mcp_messages.verify_initialization(result)
        self._initialized = True
        try:
            await self._wait(self._send(_record(mcp_messages.initialized_notification())), cancel_check)
        except OSError:
            self.close()
            raise McpError("Could not finish initializing the MCP stdio server") from None
        return await mcp_messages.discover_tools(self.profile.tools, self._call, cancel_check)

    async def call_tool(self, name, arguments, cancel_check, *, parameters=None):
        if not self._initialized or name not in self.profile.tools or parameters:
            raise McpError("MCP tool is not approved on this connection")
        # Do not leave an abandoned reply on a live pipe, or retry an RPC
        # against either that pipe or a new process after cancellation.
        try:
            return await self._call("tools/call", {"name": name, "arguments": arguments}, cancel_check)
        finally:
            if self.closed:
                try:
                    await self.aclose()
                except McpError:
                    # The operation's result (or cancellation) has already
                    # been decided. Report native cleanup only to the owner.
                    self._notify_cleanup_failure()
