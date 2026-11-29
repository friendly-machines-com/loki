"""Conversation-owned, initialized MCP over a restricted local process.

Jobs can't own this exchange: their stdin is closed, and their output files
are not an RPC channel. Use the same restricted launcher but own three pipes
and the native stop handle here (POSIX process group or Windows Job Object).
The child receives no owner channel, credential capability or ambient environment.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from typing import Any, TypeVar

from . import host_process, mcp_messages, mcp_profiles, streams
from .lifetimes import OperationCancelled, finish_cleanup, wait_with_cancel
from .mcp_messages import McpCancelled, McpError


# Common native subprocess reader limit. This is a record cap, not a timeout.
_MAX_LINE_BYTES = 64 * 1024
_Result = TypeVar("_Result")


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

    def __init__(self, profile: mcp_profiles.McpStdioProfile, create_exec):
        self.profile = profile
        self._create_exec = create_exec
        self._process = None
        self._observers = []
        self._retirement: asyncio.Task | None = None
        self._pending: _PendingRequest | None = None
        self._next_id = 0
        self._initialized = False
        self.closed = False

    def close(self, error=None):
        """Revoke synchronously, including during a tentative startup."""
        self.closed = True
        pending = self._pending
        if pending is not None and not pending.response.done():
            pending.response.set_exception(error or McpError("MCP stdio server disconnected"))
            pending.response.exception()  # The writer may have failed before awaiting this reply.
        process = self._process
        if process is not None and self._retirement is None:
            retirement = asyncio.create_task(self._retire(process), name="MCP stdio retirement")
            self._retirement = retirement
            retirement.add_done_callback(lambda task: task.exception() if not task.cancelled() else None)

    async def aclose(self):
        self.close()
        retirement = self._retirement
        if retirement is not None:
            try:
                await finish_cleanup(retirement)
            except (OSError, RuntimeError):
                raise McpError("Could not finish closing the MCP stdio server") from None

    async def _retire(self, process):
        try:
            # Windows owns the kernel Job Object. POSIX aclose instead owns
            # the guardian's stop pipe; the runtime never signals its PGID.
            if sys.platform == "win32":
                try:
                    host_process.signal_group(process, None, host_process.FORCE)
                except ProcessLookupError:
                    pass
        finally:
            try:
                for task in self._observers:
                    task.cancel()
                try:
                    await process.aclose()
                    if sys.platform == "win32":
                        while host_process.group_exists(process, None):
                            await asyncio.sleep(0.05)
                finally:
                    await asyncio.gather(*self._observers, return_exceptions=True)
            finally:
                host_process.release_group(process)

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
            process = await self._create_exec(
                *self.profile.argv, cwd=self.profile.cwd, env=_environment(), close_fds=True,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                owning=False, owned_group=True, before_resume=admitted, **host_process.spawn_kwargs(),
            )
            self._process = process
            admitted()

        try:
            await self._wait(acquire(), lambda: self.closed or cancel_check())
        except (OSError, ValueError):
            raise McpError("Could not start the approved MCP stdio program") from None
        process = self._process
        if process is None:
            raise McpError("MCP stdio server has not started")
        stdout = process.stdout
        stderr = process.stderr
        if stdout is None or stderr is None or process.stdin is None:
            self.close()
            raise McpError("MCP stdio server pipes are unavailable")
        # Observers borrow the handles actually acquired by this launch, not
        # the optional startup slot used to publish ownership to cancellation.
        self._observers = [
            asyncio.create_task(self._read_stdout(stdout), name="MCP stdio replies"),
            asyncio.create_task(self._drain_stderr(stderr), name="MCP stdio stderr"),
            asyncio.create_task(self._watch_exit(process), name="MCP stdio exit"),
        ]

    async def _send(self, frame: bytes) -> None:
        process = self._process
        if self.closed or process is None:
            raise McpError("MCP stdio server is disconnected")
        stdin = process.stdin
        if stdin is None:
            raise McpError("MCP stdio server input is unavailable")
        # One event-loop thread writes complete records before yielding to
        # drain; remote requests cannot interleave bytes with an outbound RPC.
        stdin.write(frame + b"\n")
        await stdin.drain()

    async def _watch_exit(self, process):
        try:
            await process.wait()
        finally:
            self.close(McpError("MCP stdio server exited"))

    async def _drain_stderr(self, stderr: streams.BufferedReader) -> None:
        try:
            while await stderr.read(8192):
                # Child diagnostics are not model data or terminal controls.
                pass
        except OSError:
            self.close(McpError("MCP stdio server lost its diagnostic stream"))

    async def _read_stdout(self, stdout: streams.BufferedReader) -> None:
        count = 0
        try:
            while not self.closed:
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
                        await self._send(mcp_messages.encode(reply, _MAX_LINE_BYTES))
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
        frame = mcp_messages.encode({"jsonrpc": "2.0", "id": number, "method": method, "params": params}, _MAX_LINE_BYTES)
        pending = _PendingRequest(number, asyncio.get_running_loop().create_future())
        self._pending = pending

        async def exchange() -> dict[str, object]:
            await self._send(frame)
            return await pending.response

        try:
            result = await self._wait(exchange(), cancel_check)
        except OSError:
            self.close()
            raise McpError("MCP stdio write failed; the request was not repeated") from None
        finally:
            self._pending = None
            if not pending.response.done():
                pending.response.cancel()
        return mcp_messages.reply_result(result, pending.request_id)

    async def discover(self, cancel_check):
        await self._launch(cancel_check)
        result = await self._call("initialize", mcp_messages.initialization_params(), cancel_check)
        mcp_messages.verify_initialization(result)
        self._initialized = True
        try:
            await self._wait(self._send(mcp_messages.encode(mcp_messages.initialized_notification(), _MAX_LINE_BYTES)), cancel_check)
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
                await self.aclose()
