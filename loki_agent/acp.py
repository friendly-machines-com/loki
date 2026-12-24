"""ACP front process: transport owner and isolated-session registry.

Each live ACP session owns one worker process.  A :class:`WorkerChannel` is
the sole reader of that process's stdout and multiplexes replies by request
id.  This is the essential concurrency invariant: prompts and cancellation
may overlap, but two coroutines must never race to read the same byte stream.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import json
import logging
import os
import sys
import uuid

from . import diagnostics
from . import (
    __version__,
    acp_events,
    acps,
    credential_supervisors,
    authentications,
    runtime_isolation,
    savefiles,
    paths,
    streams,
    texts,
)
from .connections import (
    ConnectionDescriptor,
    ConnectionDescriptorError,
    connection_display_fields,
)
from .credentials import CredentialInventory, CredentialStore
from .lifetimes import discard_reply, finish_cleanup
# The Ask bounds are the tool's public contract and live with the tool
# definition; the front validates against the same values instead of
# restating them. Model-authored questions are rendered by the client,
# so the caps exist to bound what the front will carry at all.
from .tool_contracts import (
    ASK_MAX_DESCRIPTION_CHARS,
    ASK_MAX_LABEL_CHARS,
    ASK_MAX_OPTIONS,
    ASK_MAX_QUESTION_CHARS,
    ASK_MIN_OPTIONS,
)
from .paths import chat_log_dir_for
from .runtime_isolation import RuntimeIsolationError

logger = logging.getLogger(__name__)
# The front owns the fallback workspace for session discovery; a client-supplied
# cwd selects a different root without changing this process's startup context.
CHAT_LOG_DIR = paths.chat_log_dir_for(os.getcwd())

AGENT_INFO = {
    "name": "loki",
    "title": "Loki",
    "version": __version__,
}

SESSION_METHODS = (
    "session/prompt",
    "session/cancel",
    "session/set_config_option",
)

RESTORE_METHODS = (
    "session/load",
    "session/resume",
)


class PromptReplyLost(acps.TransportError):
    """The v2 front cannot report either insertion or rejection.

    An RPC error promises no insertion. Only the worker decides that, and
    it may have saved the message or run a live-only command before dying.
    Neither a retry key nor an untrusted, possibly incomplete chat log is
    a receipt. End the connection with the request unanswered instead.
    """

    def __init__(self):
        super().__init__('Could not confirm whether your message was accepted. '
                         'Check the conversation before sending it again.')


class WorkerChannel:
    """One request multiplexer around one worker subprocess."""

    def __init__(self, session_id: str,
                 process: streams.Process,
                 forward, credential_delegation=None, reverse_handler=None):
        self.session_id = session_id
        self.process = process
        self.forward = forward
        self.reverse_handler = reverse_handler
        self.credential_delegation = credential_delegation
        self._pending: dict[str, asyncio.Future] = {}
        # Only v2 prompts need withdrawal before their insertion ACK. Keep the
        # external/internal ID spaces distinct; neither ID is executable state.
        self._cancellable_prompts: dict = {}
        self._next_request_id = 0
        self._write_lock = asyncio.Lock()
        self._closed = False
        self._reader_task = asyncio.create_task(
            self._read_messages(),
            name=f"acp-worker-reader-{session_id}",
        )

    async def request(
            self, method: str, params: dict,
            forwarded: asyncio.Event | None = None, *, cancellation_id=None):
        if self._closed or self.process.returncode is not None:
            raise acps.TransportError(
                f"worker for {self.session_id} is not running")
        self._next_request_id += 1
        request_id = (
            f"front-{self.session_id}-{self._next_request_id}")
        future = asyncio.get_running_loop().create_future()
        insertion = {"sent": False, "cancelled": False}
        if cancellation_id is not None:
            self._cancellable_prompts[cancellation_id] = insertion
        try:
            message = acps.request(request_id, method, params)
            encoded = acps.encode_message(message)
            async with self._write_lock:
                if self._closed or self.process.returncode is not None or self.process.stdin is None:
                    raise acps.TransportError(
                        f"worker for {self.session_id} is closed")
                if insertion["cancelled"]:
                    raise acps.TransportError("Request cancelled before insertion", code=-32800)
                self._pending[request_id] = future
                self.process.stdin.write(encoded)
                insertion["sent"] = True
                try:
                    await self.process.stdin.drain()
                except asyncio.CancelledError:
                    if cancellation_id is None:
                        raise
                    # Session close sends EOF before joining sent insertions.
                    # Even cancellation here must wait for the worker's reply.
                except Exception:
                    if cancellation_id is None:
                        raise
                    # Losing the write pipe does not discard a decision still
                    # buffered in stdout. End input and let the sole reader
                    # deliver that decision or report loss of the channel.
                    self._closed = True
                    with contextlib.suppress(OSError):
                        self.process.stdin.close()
            if forwarded is not None:
                forwarded.set()
            reply = await future if cancellation_id is None else await self._insertion_reply(future)
            if 'error' in reply:
                error = reply.get('error') or {}
                raise acps.TransportError(str(error.get('message') or 'worker error'),
                                          code=error.get('code', acps.INTERNAL_ERROR))
            return reply.get('result')
        finally:
            self._pending.pop(request_id, None)
            discard_reply(future)
            if cancellation_id is not None:
                self._cancellable_prompts.pop(cancellation_id, None)

    @staticmethod
    async def _insertion_reply(future):
        # The reader returns both kinds of explicit RPC reply as data. Its
        # exceptions describe transport loss, never a worker rejection.
        try:
            reply = await finish_cleanup(future, preserve_failure=True)
        except acps.TransportError as error:
            raise PromptReplyLost() from error
        if reply.get('jsonrpc') != '2.0' or ('result' in reply) == ('error' in reply):
            raise PromptReplyLost()
        if 'error' in reply:
            error = reply['error']
            if not isinstance(error, dict) or type(error.get('code')) is not int or not isinstance(error.get('message'), str):
                raise PromptReplyLost()
        else:
            result = reply['result']
            if not isinstance(result, dict) or not isinstance(result.get('messageId'), str) or not result['messageId']:
                raise PromptReplyLost()
        return reply

    def cancel_prompt(self, cancellation_id):
        # The worker inserts synchronously on receipt. Withdrawals while waiting
        # for this channel's write lock can still prevent insertion; after send,
        # wire order commits the prompt before any subsequent cancellation.
        insertion = self._cancellable_prompts.get(cancellation_id)
        if insertion is not None and not insertion["sent"]:
            insertion["cancelled"] = True

    async def respond(self, request_id, result=None, error=None):
        """Answer one worker-initiated reverse request.

        Best effort by design: a worker that is closing or gone cannot
        receive the answer, and its pending request future dies with the
        reader's failure fanout.
        """
        try:
            encoded = acps.encode_message(acps.response(request_id, result=result, error=error))
        except acps.TransportError as failure:
            encoded = acps.encode_message(acps.error_response(
                request_id, {'code': failure.code, 'message': str(failure)}))
        try:
            async with self._write_lock:
                if self._closed or self.process.stdin is None:
                    return
                self.process.stdin.write(encoded)
                await self.process.stdin.drain()
        except (BrokenPipeError, ConnectionError, OSError):
            pass

    async def _read_messages(self):
        failure = None
        try:
            while True:
                raw = await self.process.stdout.readline()
                if not raw:
                    return_code = await self.process.wait()
                    failure = acps.TransportError(
                        f"worker for {self.session_id} exited "
                        f"with status {return_code}")
                    break
                try:
                    message = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    failure = acps.TransportError(
                        f"worker for {self.session_id} emitted invalid "
                        f"JSON: {error}")
                    break
                if not isinstance(message, dict):
                    failure = acps.TransportError(
                        f"worker for {self.session_id} emitted a "
                        "non-object message")
                    break

                request_id = message.get("id")
                method = message.get("method")
                if method is not None:
                    if request_id is not None:
                        # A worker-initiated request. The front owns the only
                        # sanctioned path back to the client, so reverse
                        # requests dispatch there instead of forward.
                        if self.reverse_handler is not None:
                            self.reverse_handler(message)
                        else:
                            # No handler is a front bug, and a worker bug must
                            # surface as an answer, never as a dropped message
                            # that leaves the worker awaiting a reply forever.
                            await self.respond(request_id, error={
                                "code": acps.METHOD_NOT_FOUND,
                                "message": (
                                    "front cannot accept worker requests"),
                            })
                        continue
                    # Only notifications belong on the outward channel. Don't
                    # drain a streaming worker into a stalled editor's buffer.
                    ready = self.forward(message)
                    if isinstance(ready, asyncio.Event):
                        await ready.wait()
                    continue
                if request_id is not None:
                    future = self._pending.get(str(request_id))
                    if future is None or future.done():
                        # Internal worker replies are never client messages.
                        # A late reply can legitimately arrive after its
                        # caller was cancelled; discard it.
                        continue
                    future.set_result(message)
        except asyncio.CancelledError:
            failure = acps.TransportError(
                f"worker channel for {self.session_id} closed")
            raise
        except (BrokenPipeError, ConnectionError, OSError) as error:
            failure = acps.TransportError(
                f"worker channel for {self.session_id} failed: {error}")
        except ValueError as error:
            # A retained over-limit line cannot be retried. Retire this channel
            # and fail its requests through the normal owner, not a reader crash.
            failure = acps.TransportError(f'worker emitted an invalid ACP frame: {error}')
        finally:
            self._closed = True
            try:
                if self.credential_delegation is not None:
                    try:
                        self.credential_delegation.revoke_now()
                    finally:
                        await self.credential_delegation.close()
                    self.credential_delegation = None
            finally:
                # A failed capability close is not permission to strand replies.
                failure = failure or acps.TransportError(
                    f"worker for {self.session_id} closed")
                for future in list(self._pending.values()):
                    if not future.done():
                        future.set_exception(failure)

    async def close(self):
        self._closed = True
        delegation = self.credential_delegation

        async def retire():
            async with contextlib.AsyncExitStack() as cleanup:
                if delegation is not None:
                    cleanup.push_async_callback(delegation.close)
                # Leader exit alone does not retire the worker's transport
                # and observers. Join the process owner's cleanup as well.
                cleanup.push_async_callback(self.process.aclose)
                try:
                    try:
                        if self.process.stdin is not None:
                            self.process.stdin.close()
                            with contextlib.suppress(BrokenPipeError, ConnectionError, OSError):
                                await self.process.stdin.wait_closed()
                    finally:
                        # The worker joins its prompt and jobs. An outer elapsed
                        # escalation can interrupt that cleanup, not complete it.
                        await self.process.wait()
                finally:
                    if not self._reader_task.done():
                        self._reader_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, acps.TransportError):
                        await self._reader_task
            self.credential_delegation = None

        try:
            if delegation is not None:
                delegation.revoke_now()
        finally:
            # SessionOperations already owns the retained front-close task.
            # Join its retirement here; do not introduce another close owner.
            await finish_cleanup(retire(), preserve_failure=sys.exc_info()[0] is not None)


class SessionOperations:
    """Front-owned lifetime of one session, including its provisional worker.

    There is no prompt queue here. A configuration/open operation excludes new
    ordinary requests for this session; conflicting requests fail explicitly.
    The object, rather than its reusable session ID, owns tasks and approvals.
    """

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.state = "opening"
        self.channel = None
        self.delegation = None
        self.changing = False
        self.tasks: set[asyncio.Task] = set()
        # Ask-the-user operations awaiting the client. session/cancel
        # cancels them so an abandoned question cannot outlive its turn.
        self.pending_asks: set[asyncio.Task] = set()
        self.client_requests: set[str] = set()
        self.forwarded = asyncio.Event()
        self.forwarded.set()
        self.cleanup = None


class Front:
    def __init__(
            self, read, write, credentials: CredentialStore,
            credential_storage=None, *, allow_abstract_unix: bool = False):
        self.read = read
        self._write = write
        self.credential_supervisor = (
            credential_supervisors.CredentialSupervisor(
                credentials, credential_storage))
        self.environment = self.credential_supervisor.environment
        self.credential_broker = self.credential_supervisor.broker
        # New and resumed workers use the front's invocation permission, not
        # parameters from the editor or restored session data.
        self._allow_abstract_unix = allow_abstract_unix
        self._sessions: dict[str, SessionOperations] = {}
        self._connected = True
        self._lost_reply: asyncio.Future | None = None
        self._tasks: set[asyncio.Task] = set()
        self._client_requests: dict[str, asyncio.Future] = {}
        self._next_client_request_id = 0
        self._client_supports_form_elicitation = False
        self._client_supports_compaction = False
        self._client_supports_notices = False
        # This live connection selects its dialect before any session work.
        # Failed repeated initialization cannot replace the last success.
        self.protocol_version = None
        self._initialization_locked = False
        # Withdrawal before forwarding is distinct from cancelling an already
        # inserted prompt. This lookup borrows live RPC ownership, not a log.
        self._v2_prompt_cancellations: dict = {}

    @property
    def workers(self) -> dict[str, WorkerChannel]:
        """Published channels only; ownership lives in _sessions."""
        return {session_id: owner.channel
                for session_id, owner in self._sessions.items()
                if owner.state == "active"}

    @property
    def credentials(self) -> CredentialInventory:
        return self.credential_supervisor.inventory

    def write(self, message):
        # Worker notifications also come through here while shutdown joins
        # the remaining sessions. Nothing may restart a failed connection.
        if self._connected:
            return self._write(message)

    async def run(self):
        # A session operation cannot join shutdown (which joins it), and a
        # client awaiting its reply may keep stdin open forever. Wake this
        # connection owner just as EOF would, without cancelling its caller.
        self._lost_reply = asyncio.get_running_loop().create_future()
        tasks = []
        try:
            if self.credential_supervisor.startup_pending:
                # Keep the reader live while startup waits on an external
                # refresh. EOF must not cancel the other supervisor's exchange.
                tasks.append(asyncio.create_task(self.credential_supervisor.prepare_startup()))
            reader = asyncio.create_task(self._dispatch_input())
            tasks.append(reader)
            waiting = [*tasks, self._lost_reply]
            while reader in waiting:
                done, waiting = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
                if self._lost_reply in done:
                    raise self._lost_reply.result()
                for task in done:
                    task.result()
        finally:
            self._lost_reply = None
            for task in tasks:
                task.cancel()
            try:
                await self.shutdown()
            finally:
                await finish_cleanup(asyncio.gather(*tasks, return_exceptions=True),
                                     preserve_failure=sys.exc_info()[0] is not None)

    async def _dispatch_input(self):
        async for message in self.read():
            if self.protocol_version is None and message.get("method") not in [None, "initialize"]:
                # The wire connection has no dialect/capabilities yet.
                # Direct resource-owner methods remain usable internally;
                # uninitialized peers cannot create workers or send controls.
                if message.get("id") is not None:
                    self._error(message, acps.TransportError("initialize is required first", code=acps.INVALID_REQUEST))
                continue
            self.handle(message)
        # The reader is now a separate task even without a startup refresh.
        # Invalidate admission at EOF, not when run() next gets a timeslice.
        self._connected = False

    async def shutdown(self):
        self._connected = False
        owners = list(self._sessions.values())
        try:
            with contextlib.ExitStack() as cleanup:
                for owner in reversed(owners):
                    cleanup.callback(self._begin_close, owner)
        finally:
            cleanups = {owner.cleanup for owner in owners if owner.cleanup is not None}
            tasks = list(self._tasks - cleanups)
            # _begin_close already cancelled session operations. A second cancel
            # could interrupt their acquisition-failure cleanup while it unwinds.
            for task in tasks:
                if not task.cancelling():
                    task.cancel()
            for future in self._client_requests.values():
                future.cancel()
            self._client_requests.clear()
            # A revoke/close failure must not skip any other session or abandon
            # the existing cleanup owners through another caller cancellation.
            outcomes = await finish_cleanup(
                asyncio.gather(*tasks, *cleanups, return_exceptions=True),
                preserve_failure=sys.exc_info()[0] is not None)
            failures = [error for error in outcomes if isinstance(error, Exception)]
            if len(failures) == 1:
                raise failures[0]
            if failures:
                raise ExceptionGroup('Could not close all sessions', failures)

    def _start_task(self, coroutine, *, name: str, owner=None):
        task = asyncio.create_task(coroutine, name=name)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        if owner is not None:
            owner.tasks.add(task)
            task.add_done_callback(owner.tasks.discard)
        return task

    def _reply_ids(self, message):
        # Only the original admitted request owns the grouped replies. An
        # invalid reuse of an in-flight RPC ID must not settle that request.
        identifier = message["id"]
        if self.protocol_version == 2 and message.get("method") == "session/prompt" and isinstance(identifier, int | str):
            pending = self._v2_prompt_cancellations.get(identifier)
            if pending is not None and pending["request"] is message:
                return pending["ids"]
        return [identifier]

    def _retire_prompt(self, message):
        if self.protocol_version == 2 and message.get("method") == "session/prompt":
            for identifier in self._reply_ids(message):
                self._v2_prompt_cancellations.pop(identifier, None)

    def _error(self, message, error):
        if not self._connected:
            return
        if isinstance(error, PromptReplyLost):
            # This also leaves every joined retry unanswered. A session close
            # alone still owes those responses on the same ACP connection.
            self._connected = False
            if self._lost_reply is not None:
                self._lost_reply.set_result(error)
            return
        if message.get("id") is None:
            diagnostics.report(f"ACP notification {message.get('method')!r} failed:", repr(error))
        else:
            detail = {"code": getattr(error, "code", acps.INTERNAL_ERROR), "message": str(error)}
            data = getattr(error, "data", None)
            if data is not None:
                detail["data"] = data
            for identifier in self._reply_ids(message):
                self.write(acps.error_response(identifier, detail))

    def _reserve_session(self, session_id: object):
        if not savefiles.valid_chat_id(session_id):
            raise acps.TransportError(
                "session name is invalid", code=acps.INVALID_PARAMS)
        if session_id in self._sessions:
            raise acps.TransportError(
                f"session {session_id!r} is already active",
                code=acps.INVALID_PARAMS)
        owner = SessionOperations(session_id)
        self._sessions[session_id] = owner
        return owner

    def _check_owner(self, owner):
        if (not self._connected or self._sessions.get(owner.session_id) is not owner
                or owner.state == "closing"):
            raise acps.TransportError("session operation was closed")
        channel = owner.channel
        if channel is not None and (
                channel._closed or channel.process.returncode is not None):
            raise acps.TransportError("session worker is not running")

    def handle(self, message: dict):
        """Route/admit synchronously; never await operation work in the reader.

        The same input stream carries approval answers and user requests. Even
        waiting for a forwarding milestone here could starve lifecycle controls.
        Admission reserves the session before scheduling, so buffered requests
        cannot race past an approval operation whose task has not started yet.
        """
        method = message.get("method")
        request_id = message.get("id")
        if method is None:
            self._resolve_client_response(message)
            return
        if not self._connected:
            return
        if ((self.protocol_version == 2 or method == "initialize")
                and "id" in message and request_id is None):
            self.write(acps.error_response(None, {"code": acps.INVALID_REQUEST, "message": "request id must not be null"}))
            return
        if request_id is None and method not in ["session/cancel", "session/close"]:
            if self.protocol_version != 2 or method != "$/cancel_request":
                return
        params = message.get("params") or {}
        owner = None
        predecessor = None
        forwarded = None
        changing = False
        prompt_key = None
        try:
            if not isinstance(params, dict):
                raise acps.TransportError(
                    "request params must be an object", code=acps.INVALID_PARAMS)
            if method == "initialize":
                # No await/resource acquisition is needed. Publish negotiation
                # synchronously before subsequent buffered requests are admitted.
                result = self.initialize(params)
                self.write(acps.response(request_id, result=result))
                return
            if self.protocol_version is not None and request_id is not None:
                self._initialization_locked = True
            if self.protocol_version == 2:
                if method == "$/cancel_request":
                    target = params.get("requestId")
                    if not isinstance(target, bool) and (isinstance(target, str) or isinstance(target, int)):
                        pending = self._v2_prompt_cancellations.get(target)
                        if pending is not None:
                            pending["cancelled"] = True
                            channel = pending["owner"].channel
                            if channel is not None:
                                channel.cancel_prompt(pending["ids"][0])
                    return
                if method == "session/load":
                    raise acps.TransportError("use session/resume with replayFrom", code=acps.METHOD_NOT_FOUND)
                if method == "session/resume":
                    cursor = params.get("replayFrom")
                    if cursor is not None and (not isinstance(cursor, dict) or cursor.get("type") != "start"):
                        raise acps.TransportError("unsupported replayFrom cursor", code=acps.INVALID_PARAMS)
                if method == "session/set_config_option" and (params.get("type") != "id" or not isinstance(params.get("value"), str)):
                    raise acps.TransportError("this config option requires type id and a string value", code=acps.INVALID_PARAMS)
            if method == "session/new" or method in RESTORE_METHODS:
                self._validate_session_setup(params)
                self._working_directory(params)
                session_id = (f"loki-{uuid.uuid4()}"
                              if method == "session/new"
                              else params.get("sessionId"))
                owner = self._reserve_session(session_id)
                changing = True
            elif method in SESSION_METHODS or method == "session/close":
                session_id = params.get("sessionId")
                owner = self._sessions.get(session_id)
                if owner is None or owner.state == "closing":
                    raise acps.TransportError(
                        f"unknown session {session_id!r}",
                        code=-32002 if self.protocol_version == 2 else acps.INVALID_PARAMS,
                        data={"sessionId": session_id} if self.protocol_version == 2 else None)
                if method == "session/close":
                    self._begin_close(owner)
                    self._start_task(
                        self._answer(message, owner=owner),
                        name=f"acp-client-close-{request_id}")
                    return
                if method != "session/cancel" and (
                        owner.state == "opening" or owner.changing):
                    raise acps.TransportError(
                        "session configuration or approval is pending; "
                        "request was not executed",
                        code=acps.INVALID_PARAMS)
                if owner.state != "active":
                    raise acps.TransportError(
                        f"unknown session {session_id!r}",
                        code=-32002 if self.protocol_version == 2 else acps.INVALID_PARAMS,
                        data={"sessionId": session_id} if self.protocol_version == 2 else None)
                if self.protocol_version == 2 and method == "session/cancel":
                    # Receipt defines the cancellation cutoff, including prompts
                    # still waiting at the front rather than already inserted by
                    # the worker. Other sessions and later submissions survive.
                    for identifier, pending in self._v2_prompt_cancellations.items():
                        if pending["owner"] is owner and identifier == pending["ids"][0]:
                            pending["cancelled"] = True
                            owner.channel.cancel_prompt(identifier)
                predecessor = owner.forwarded
                if method == "session/prompt":
                    if self.protocol_version == 2:
                        if request_id in self._v2_prompt_cancellations:
                            raise acps.TransportError("request id is already pending", code=acps.INVALID_REQUEST)
                        prompt_key = acps.prompt_key(params)
                        # Only the front can see retries while insertion is still
                        # waiting to reach the worker. Join the one forwarding
                        # and withdrawal decision, but give each RPC its reply.
                        # After a cancellation cutoff a new attempt stands alone.
                        if prompt_key is not None:
                            joined = next((p for p in self._v2_prompt_cancellations.values()
                                           if p["owner"] is owner and p["key"] == prompt_key and not p["cancelled"]), None)
                            if joined is not None:
                                joined["ids"].append(request_id)
                                self._v2_prompt_cancellations[request_id] = joined
                                return
                    forwarded = asyncio.Event()
                    owner.forwarded = forwarded
                changing = method == "session/set_config_option"
            if changing:
                owner.changing = True
            task = self._start_task(
                self._operate(message, owner, predecessor, forwarded, changing),
                name=f"acp-client-request-{request_id}", owner=owner)
            if self.protocol_version == 2 and method == "session/prompt":
                self._v2_prompt_cancellations[request_id] = {
                    "owner": owner, "cancelled": False, "request": message, "key": prompt_key, "ids": [request_id]}
            task.add_done_callback(
                lambda task: self._cancelled_before_start(task, message, forwarded))
        except Exception as error:
            self._error(message, error)

    def _cancelled_before_start(self, task, message, forwarded):
        # Cancelling a task before its first scheduling never enters its try/
        # finally. Supply that request's missing response and forwarding release.
        # _operate handles an entered task's cancellation and returns normally,
        # so this callback cannot send a second response for that case.
        if task.cancelled():
            if forwarded is not None:
                forwarded.set()
            try:
                self._error(message, acps.TransportError(
                    "session operation was closed",
                    code=-32800 if self.protocol_version == 2 and message.get("method") == "session/prompt" else acps.INTERNAL_ERROR))
            finally:
                self._retire_prompt(message)

    async def _operate(self, message, owner, predecessor, forwarded, changing):
        try:
            # Reuse the existing prompt-forwarded boundary, but wait in the
            # operation, not the reader. A following effort update/cancel must
            # reach the worker after the prompt whose snapshot it follows.
            # This is not a queue behind approval: those requests were rejected
            # synchronously at admission above.
            if predecessor is not None:
                await predecessor.wait()
            if owner is not None:
                self._check_owner(owner)
            await self._answer(message, forwarded=forwarded, owner=owner)
        except asyncio.CancelledError:
            self._error(message, acps.TransportError(
                "session operation was closed",
                code=-32800 if self.protocol_version == 2 and message.get("method") == "session/prompt" else acps.INTERNAL_ERROR))
            return
        except Exception as error:
            self._error(message, error)
        finally:
            self._retire_prompt(message)
            if forwarded is not None:
                forwarded.set()
            if changing:
                owner.changing = False
            if owner is not None and owner.state == "opening":
                # An open which failed before _open_worker (e.g. validation)
                # must not leave an ID reserved after its request completes.
                if self._sessions.get(owner.session_id) is owner:
                    del self._sessions[owner.session_id]

    def _begin_close(self, owner):
        if owner.cleanup is not None:
            return owner.cleanup
        # Invalidation is synchronous: an already-buffered acceptance must not
        # publish a worker or write a pin after this close wins admission.
        owner.state = "closing"
        try:
            if self.protocol_version == 2 and owner.channel is not None and owner.channel.process.stdin is not None:
                # EOF ends worker admission before we join insertion requests.
                # Otherwise a held v2 prompt and cleanup could await each other.
                owner.channel.process.stdin.close()
        finally:
            try:
                if owner.delegation is not None:
                    owner.delegation.revoke_now()
            finally:
                # Every independent revocation/retirement survives a prior close
                # failure. Retain the same cleanup owner, never another closer.
                for request_id in owner.client_requests:
                    future = self._client_requests.pop(request_id, None)
                    if future is not None:
                        future.cancel()
                tasks = list(owner.tasks)
                for task in tasks:
                    if not task.cancelling():
                        task.cancel()
                owner.cleanup = self._start_task(
                    self._finish_close(owner, tasks),
                    name=f"acp-session-close-{owner.session_id}")
        return owner.cleanup

    async def _finish_close(self, owner, tasks):
        await asyncio.gather(*tasks, return_exceptions=True)
        if owner.channel is not None:
            await owner.channel.close()
        elif owner.delegation is not None:
            await owner.delegation.close()
        # Failure is not retirement. Keep the existing closing owner and its
        # control resources reachable rather than silently permitting ID reuse.
        if self._sessions.get(owner.session_id) is owner:
            del self._sessions[owner.session_id]

    def _worker_finished(self, owner, task):
        # A dead worker must also release a caller awaiting the *client*, not
        # just the worker request futures resolved by WorkerChannel itself.
        if not task.cancelled():
            error = task.exception()
            if error is not None:
                logger.error("ACP worker reader failed: %r", error)
        if owner.state != "closing":
            self._begin_close(owner)

    async def _answer(
            self, message: dict, forwarded: asyncio.Event | None = None,
            owner=None):
        method = message.get("method")
        request_id = message.get("id")
        try:
            result = await self.dispatch(
                method,
                message.get("params") or {},
                request_id=request_id,
                forwarded=forwarded,
                owner=owner,
            )
        except Exception as error:
            self._error(message, error)
            return
        finally:
            if forwarded is not None:
                forwarded.set()
        if not self._connected or request_id is None:
            return
        updates = None
        if isinstance(result, dict):
            updates = result.pop("lokiUpdates", None)
            if self.protocol_version == 2:
                if "configOptions" in result:
                    result["configOptions"] = acp_events.config_options_v2(result["configOptions"])
                if method in ["session/new", "session/resume"] and updates:
                    for update in updates:
                        if update.get("sessionUpdate") == "available_commands_update":
                            result["availableCommands"] = acp_events.commands_v2(update["availableCommands"])
                    updates = [update for update in updates if update.get("sessionUpdate") != "available_commands_update"]
        outgoing = [acps.response(identifier, result=result) for identifier in self._reply_ids(message)]
        if updates:
            # The client learns the session before commands and current plan.
            # These are fresh state, not conversation replay on resume.
            session_id = result.get("sessionId")
            if not isinstance(session_id, str) or not session_id:
                session_id = (message.get("params") or {}).get("sessionId")
            if isinstance(session_id, str) and session_id:
                for update in updates:
                    outgoing.append(acps.notification("session/update", {
                        "sessionId": session_id,
                        "update": acp_events.update_v2(update) if self.protocol_version == 2 else update,
                    }))
        try:
            # Check the whole publication before acknowledging success. The
            # client's id/envelope can make a worker-sized result too large.
            for packet in outgoing:
                for _encoded in acps.encoded_messages(packet):
                    del _encoded
            for packet in outgoing:
                self.write(packet)
        except Exception as error:
            if self.protocol_version == 2 and method == 'session/prompt':
                # Insertion succeeded. A local delivery failure, even halfway
                # through joined replies, cannot turn success into rejection.
                raise PromptReplyLost() from error
            if not isinstance(error, acps.TransportError):
                raise
            if owner is not None and (method == 'session/new' or method in RESTORE_METHODS):
                owner.state = 'closing'
                # This open operation is itself owned by owner.tasks; do not
                # join it through _begin_close while retiring failed publication.
                await finish_cleanup(self._finish_close(owner, []), preserve_failure=True)
            self._error(message, error)

    async def dispatch(
            self, method: str, params: dict, request_id=None,
            forwarded: asyncio.Event | None = None, owner=None):
        if method == "initialize":
            return self.initialize(params)
        if method == "session/new":
            return await self.new_session(params, owner=owner)
        if method in RESTORE_METHODS:
            return await self.restore_session(
                method, params, request_id=request_id, owner=owner)
        if method == "session/list":
            return await self.list_sessions(params)
        if method == "session/close":
            return await self.close_session(params, owner=owner)
        if method in SESSION_METHODS:
            return await self.forward_to_worker(
                method, params, forwarded=forwarded,
                request_id=request_id, owner=owner)
        raise acps.TransportError(
            f"method not found: {method}", code=acps.METHOD_NOT_FOUND)

    def initialize(self, params: dict) -> dict:
        selected = acps.negotiate_protocol_version(params)
        if self._initialization_locked:
            raise acps.TransportError("initialize cannot be repeated after another request", code=acps.INVALID_REQUEST)
        if selected == 2 and params["protocolVersion"] == 2:
            info = params.get("info")
            if (not isinstance(info, dict) or not isinstance(info.get("name"), str)
                    or not isinstance(info.get("version"), str)):
                raise acps.TransportError("v2 info requires name and version strings", code=acps.INVALID_PARAMS)
        # A newer requested schema may not carry the selected version's fields;
        # ignore unparseable downgrade data and let the client reinitialize.
        client_capabilities = params.get("capabilities" if selected == 2 else "clientCapabilities")
        if not isinstance(client_capabilities, dict):
            client_capabilities = {}
        session_capabilities = client_capabilities.get("session")
        compaction = selected == 2 or (
            isinstance(session_capabilities, dict)
            and isinstance(session_capabilities.get("compaction"), dict))
        elicitation = client_capabilities.get("elicitation")
        form_elicitation = (
            isinstance(elicitation, dict)
            and isinstance(elicitation.get("form"), dict)
        )
        self.protocol_version = selected
        self._client_supports_compaction = compaction
        self._client_supports_notices = (isinstance(session_capabilities, dict)
                                         and isinstance(session_capabilities.get("notices"), dict))
        self._client_supports_form_elicitation = form_elicitation
        if selected == 2:
            return {"protocolVersion": 2, "info": dict(AGENT_INFO),
                    "capabilities": {"session": {}}, "authMethods": []}
        return {
            "protocolVersion": selected,
            "agentInfo": AGENT_INFO,
            "authMethods": [],
            "agentCapabilities": {
                "loadSession": True,
                "promptCapabilities": {
                    "image": False,
                    "audio": False,
                    "embeddedContext": False,
                },
                "mcpCapabilities": {
                    "http": False,
                    "sse": False,
                },
                "sessionCapabilities": {
                    "list": {},
                    "resume": {},
                    "close": {},
                },
            },
        }

    def _resolve_client_response(self, message: dict) -> None:
        request_id = message.get("id")
        future = self._client_requests.get(str(request_id))
        if future is None or future.done():
            return
        if "error" in message:
            error = message.get("error")
            if not isinstance(error, dict):
                future.set_exception(acps.TransportError(
                    "ACP client response has an invalid error object",
                    code=acps.INVALID_PARAMS))
                return
            future.set_exception(acps.TransportError(
                str(error.get("message") or "ACP client request failed"),
                code=error.get("code", acps.INTERNAL_ERROR),
            ))
        elif "result" in message:
            future.set_result(message.get("result"))
        else:
            future.set_exception(acps.TransportError(
                "ACP client response has neither result nor error",
                code=acps.INVALID_PARAMS,
            ))

    async def _request_client(self, method: str, params: dict, *, owner):
        self._check_owner(owner)
        self._next_client_request_id += 1
        request_id = f"loki-{self._next_client_request_id}"
        future = asyncio.get_running_loop().create_future()
        self._client_requests[request_id] = future
        owner.client_requests.add(request_id)
        try:
            self.write(acps.request(request_id, method, params))
            result = await future
            self._check_owner(owner)
            return result
        finally:
            self._client_requests.pop(request_id, None)
            owner.client_requests.discard(request_id)

    def _worker_request(self, owner, message: dict):
        """Admit one worker-initiated reverse request (reader callback).

        The reader must not await: the ask lives as an owned task so
        lifecycle controls keep flowing while a question is open.
        """
        request_id = message.get("id")
        if request_id is None:
            return
        method = message.get("method")
        if method == "session/request_input":
            task = self._start_task(
                self._run_request_input(
                    request_id, message.get("params") or {}, owner=owner),
                name=f"acp-worker-{request_id}", owner=owner)
            owner.pending_asks.add(task)
            task.add_done_callback(owner.pending_asks.discard)
            return
        self._start_task(
            self._refuse_worker_request(
                owner.channel, request_id, method),
            name=f"acp-worker-refused-{request_id}", owner=owner)

    async def _refuse_worker_request(self, channel, request_id, method):
        # A worker bug must surface as an answer, not as a hung model tool
        # call awaiting a reply that will never come.
        if channel is not None:
            await channel.respond(request_id, error={
                "code": acps.METHOD_NOT_FOUND,
                "message": f"front does not accept {method!r} from workers",
            })

    async def _run_request_input(self, request_id, params, *, owner):
        channel = owner.channel
        try:
            result = await self._ask_user_via_elicitation(params, owner=owner)
        except asyncio.CancelledError:
            if channel is not None:
                await channel.respond(
                    request_id, result={"action": "cancelled"})
            raise
        except acps.TransportError as error:
            await channel.respond(request_id, error={
                "code": error.code, "message": str(error)})
            return
        await channel.respond(request_id, result=result)

    async def _ask_user_via_elicitation(self, params: dict, *, owner) -> dict:
        """Ask the user one model-authored question through the client.

        Worker asks are their own class, disjoint from the front-owned
        security elicitations: always session-scoped and form mode, with
        the schema built here from validated fields. A worker can never
        send the user to a URL, leave its session scope, or re-shape an
        approval form.
        """
        self._check_owner(owner)
        if not self._client_supports_form_elicitation:
            raise acps.TransportError(
                "this ACP client cannot answer model questions: no form "
                "elicitation support",
                code=acps.INVALID_PARAMS)
        forbidden = sorted({"requestId", "mode", "url", "elicitationId",
                            "sessionId"} & set(params))
        if forbidden:
            raise acps.TransportError(
                "model questions cannot set " + ", ".join(forbidden)
                + "; scope and mode belong to the front",
                code=acps.INVALID_PARAMS)
        question = params.get("question")
        if (not isinstance(question, str) or not question.strip()
                or len(question) > ASK_MAX_QUESTION_CHARS):
            raise acps.TransportError(
                "model question must be a nonempty string of at most "
                f"{ASK_MAX_QUESTION_CHARS} characters",
                code=acps.INVALID_PARAMS)
        multi_select = params.get("multiSelect", False)
        if multi_select not in [True, False]:
            raise acps.TransportError(
                "model question multiSelect must be a boolean",
                code=acps.INVALID_PARAMS)
        raw_options = params.get("options")
        if (not isinstance(raw_options, list)
                or not ASK_MIN_OPTIONS <= len(raw_options) <= ASK_MAX_OPTIONS):
            raise acps.TransportError(
                f"model question requires {ASK_MIN_OPTIONS} to "
                f"{ASK_MAX_OPTIONS} options",
                code=acps.INVALID_PARAMS)
        options = []
        for option in raw_options:
            if not isinstance(option, dict):
                raise acps.TransportError(
                    "each model question option must be an object",
                    code=acps.INVALID_PARAMS)
            label = option.get("label")
            if (not isinstance(label, str) or not label.strip()
                    or len(label) > ASK_MAX_LABEL_CHARS):
                raise acps.TransportError(
                    "model question option labels must be nonempty strings"
                    f" of at most {ASK_MAX_LABEL_CHARS} characters",
                    code=acps.INVALID_PARAMS)
            description = option.get("description")
            if description is not None and (
                    not isinstance(description, str)
                    or len(description) > ASK_MAX_DESCRIPTION_CHARS):
                raise acps.TransportError(
                    "model question option descriptions must be strings of "
                    f"at most {ASK_MAX_DESCRIPTION_CHARS} characters",
                    code=acps.INVALID_PARAMS)
            options.append((label, description))
        # The answer value is the label itself, so equal labels would make
        # an answer ambiguous.
        labels = [label for label, _ in options]
        if len(set(labels)) != len(labels):
            raise acps.TransportError(
                "model question option labels must be unique",
                code=acps.INVALID_PARAMS)
        choices = []
        for label, description in options:
            choice = {"const": label, "title": label}
            if description is not None:
                choice["description"] = description
            choices.append(choice)
        if multi_select:
            answer_schema = {
                "type": "array",
                "title": "Answer",
                "items": {"anyOf": choices},
            }
        else:
            answer_schema = {
                "type": "string",
                "title": "Answer",
                "oneOf": choices,
            }
        elicitation = {
            "sessionId": owner.session_id,
            "mode": "form",
            "message": question,
            "requestedSchema": {
                "type": "object",
                "properties": {
                    "answer": answer_schema,
                    "custom": {
                        "type": "string",
                        "title": "Other",
                        "description": (
                            "Type your own answer instead (optional)"),
                    },
                },
                "required": [],
            },
        }
        result = await self._request_client(
            "elicitation/create", elicitation, owner=owner)
        if not isinstance(result, dict):
            raise acps.TransportError(
                "ACP client answer was not an object",
                code=acps.INVALID_PARAMS)
        action = result.get("action")
        if action == "decline":
            # A decline is an answer ("no"), not an abandoned question:
            # the turn continues and the model learns the user refused.
            return {"action": "declined"}
        if action != "accept":
            # cancel and any unknown action dismiss the question; the turn
            # keeps running without an answer.
            return {"action": "cancelled"}
        content = result.get("content")
        if not isinstance(content, dict):
            raise acps.TransportError(
                "ACP client answer was missing its content object",
                code=acps.INVALID_PARAMS)
        custom = content.get("custom")
        if isinstance(custom, str) and custom.strip():
            custom = custom.strip()
        else:
            custom = None
        picks = content.get("answer")
        if multi_select:
            if picks is not None and not (
                    isinstance(picks, list)
                    and all(isinstance(item, str) for item in picks)):
                raise acps.TransportError(
                    "ACP client multi-select answer must be an array of "
                    "strings",
                    code=acps.INVALID_PARAMS)
            answer = [item for item in (picks or []) if item]
            if not answer and custom is not None:
                answer = [custom]
            if not answer:
                raise acps.TransportError(
                    "ACP client answer selected nothing",
                    code=acps.INVALID_PARAMS)
            answered = {"action": "answered", "answer": answer}
            if custom is not None and answer != [custom]:
                answered["custom"] = custom
            return answered
        if picks is not None and not isinstance(picks, str):
            raise acps.TransportError(
                "ACP client answer must be a string",
                code=acps.INVALID_PARAMS)
        if picks:
            answered = {"action": "answered", "answer": picks}
            if custom is not None:
                # The typed text supplements, never replaces, a picked
                # option.
                answered["custom"] = custom
            return answered
        if custom is not None:
            return {"action": "answered", "answer": custom}
        raise acps.TransportError(
            "ACP client answer contained no answer",
            code=acps.INVALID_PARAMS)

    async def _authorize_saved_connection(
            self, descriptor: ConnectionDescriptor,
            restore_request_id, working_directory=None, *, destinations, owner) -> None:
        if not self._client_supports_form_elicitation:
            raise acps.TransportError(
                "restoring a saved network connection requires an ACP "
                "client with form elicitation support",
                code=acps.INVALID_PARAMS,
            )
        reference = descriptor.credential_ref
        if reference is not None:
            await self.credential_broker.unapproved_destinations(reference, destinations)
        elif destinations != []:
            raise acps.TransportError("saved request destinations are invalid")
        display = list(connection_display_fields(descriptor))
        display.extend(("Request destination", destination) for destination in destinations)
        if working_directory:
            # The workspace is part of what the client approves: it is where
            # every tool reads and writes for this session.
            display.append(("Working directory", working_directory))
        facts = "\n".join(
            f"{label}: {json.dumps(value, ensure_ascii=True)}"
            for label, value in display
        )
        result = await self._request_client("elicitation/create", {
            # A restore has not committed a session yet, so ACP requires
            # request scope rather than a fabricated active-session scope.
            "requestId": restore_request_id,
            "mode": "form",
            "message": (
                "Authorize Loki to use this saved connection?\n" + facts),
            "requestedSchema": {
                "type": "object",
                "properties": {
                    "authorize": {
                        "type": "boolean",
                        "title": "Use saved connection",
                        "description": (
                            "Allow this resumed session to make requests "
                            "using the connection shown above."),
                        "default": False,
                    },
                },
                "required": ["authorize"],
            },
        }, owner=owner)
        content = (
            result.get("content")
            if isinstance(result, dict) and result.get("action") == "accept"
            else None
        )
        if not (isinstance(content, dict) and content.get("authorize") is True):
            raise acps.TransportError(
                "saved connection authorization was not accepted",
                code=acps.INVALID_PARAMS,
            )
        if reference is not None:
            await self.credential_broker.approve_destinations(
                reference, destinations, before_commit=lambda: self._check_owner(owner))

    @staticmethod
    def _working_directory(params: dict) -> str:
        cwd = params.get("cwd")
        if not isinstance(cwd, str) or not os.path.isabs(cwd):
            raise acps.TransportError(
                "session cwd must be an absolute path",
                code=acps.INVALID_PARAMS,
            )
        if not os.path.isdir(cwd):
            raise acps.TransportError(
                f"session cwd is not a directory: {cwd}",
                code=acps.INVALID_PARAMS,
            )
        return cwd

    @staticmethod
    def _validate_session_setup(params: dict):
        mcp_servers = params.get("mcpServers", [])
        if not isinstance(mcp_servers, list):
            raise acps.TransportError(
                "mcpServers must be an array",
                code=acps.INVALID_PARAMS,
            )
        if mcp_servers:
            raise acps.TransportError(
                "this Loki ACP adapter does not support MCP servers",
                code=acps.INVALID_PARAMS,
            )
        additional = params.get("additionalDirectories", [])
        if not isinstance(additional, list):
            raise acps.TransportError(
                "additionalDirectories must be an array",
                code=acps.INVALID_PARAMS,
            )
        if additional:
            raise acps.TransportError(
                "additionalDirectories were not advertised and are "
                "not supported",
                code=acps.INVALID_PARAMS,
            )

    async def _open_worker(self, *, cwd: str, open_method: str,
                           session_id: str | None = None,
                           restore_request_id=None, owner=None) -> tuple[str, dict]:
        if owner is None:
            # A restore must pass the saved name through the same reservation
            # as a wire request. Only a fresh session may generate a name.
            if open_method == "session/new" and session_id is None:
                session_id = f"loki-{uuid.uuid4()}"
            owner = self._reserve_session(session_id)
        session_id = owner.session_id
        self._check_owner(owner)
        channel = None
        process = None
        try:
            delegation = await self.credential_supervisor.delegate()
            # Close may arrive during spawn, before a WorkerChannel exists.
            # The provisional owner must already be able to revoke authority.
            owner.delegation = delegation
            try:
                # The platform seam spawns the worker contained where the
                # platform has a container (Windows AppContainer) and piped
                # on stdio everywhere; the front never launches it directly.
                storage = self.credential_supervisor.storage
                process = await runtime_isolation.start_worker(
                    cwd, self.environment, delegation,
                    allow_abstract_unix=self._allow_abstract_unix,
                    credential_directory=(storage.directory_handle
                                          if storage is not None else None))
                # Adopt the process before releasing child copies: their
                # checked native close may fail after the worker already exists.
                channel = WorkerChannel(
                    session_id, process, self.write, delegation,
                    reverse_handler=lambda message: self._worker_request(owner, message))
                owner.channel = channel
                channel._reader_task.add_done_callback(
                    lambda task: self._worker_finished(owner, task))
            except RuntimeIsolationError as error:
                raise acps.TransportError(
                    f"could not start worker: {error}",
                    code=acps.INTERNAL_ERROR,
                ) from error
            finally:
                if process is None:
                    await delegation.close()
                    owner.delegation = None
                elif channel is not None:
                    delegation.child_spawned()
            self._check_owner(owner)
            prepared = await channel.request(
                "session/prepare_open",
                {
                    "sessionId": session_id,
                    "cwd": cwd,
                    "openMethod": open_method,
                    "protocolVersion": self.protocol_version or 1,
                    # The worker advertises its ask-the-user tool only when
                    # the client can actually answer it, so the model is
                    # never given a question tool that always fails.
                    "formElicitation": self._client_supports_form_elicitation,
                    "compaction": self._client_supports_compaction,
                    "notices": self._client_supports_notices,
                },
            )
            raw_descriptor = (prepared or {}).get(
                "authorizationConnection")
            if raw_descriptor is not None:
                try:
                    descriptor = ConnectionDescriptor.from_dict(
                        raw_descriptor)
                except ConnectionDescriptorError as error:
                    raise acps.TransportError(
                        f"worker returned an invalid connection: {error}"
                    ) from error
                await self._authorize_saved_connection(
                    descriptor, restore_request_id, cwd,
                    destinations=prepared.get("authorizationDestinations"), owner=owner)
            self._check_owner(owner)
            reply = await channel.request("session/commit_open", {})
            self._check_owner(owner)
            # Publication is the commit point. Close can invalidate even a
            # provisional owner, but ordinary requests cannot reach it yet.
            owner.state = "active"
            return session_id, reply or {}
        except BaseException:
            owner.state = "closing"
            if channel is not None:
                await channel.close()
            elif process is not None:
                async def retire_unadopted():
                    try:
                        delegation.revoke_now()
                    finally:
                        try:
                            await process.aclose()
                        finally:
                            await delegation.close()
                await finish_cleanup(retire_unadopted(), preserve_failure=True)
            elif owner.delegation is not None:
                # Acquisition cleanup itself failed; that existing owner must
                # remain reachable, not be mistaken for an unused reserved ID.
                raise
            if (owner.cleanup is None
                    and self._sessions.get(session_id) is owner):
                del self._sessions[session_id]
            raise

    async def new_session(self, params: dict, owner=None) -> dict:
        # session/new is intentionally fresh. Restoration has separate
        # session/load and session/resume operations and cannot alias this.
        self._validate_session_setup(params)
        session_id, worker_reply = await self._open_worker(
            cwd=self._working_directory(params),
            open_method="session/new",
            owner=owner,
        )
        result = {"sessionId": session_id}
        config_options = worker_reply.get("configOptions")
        if config_options:
            result["configOptions"] = config_options
        updates = worker_reply.get("lokiUpdates")
        if updates:
            result["lokiUpdates"] = updates
        return result

    async def restore_session(
            self, method: str, params: dict, request_id=None, owner=None) -> dict:
        """Restore one saved session with the method's ACP replay semantics."""
        self._validate_session_setup(params)
        _, worker_reply = await self._open_worker(
            cwd=self._working_directory(params),
            open_method=("session/load" if self.protocol_version == 2 and params.get("replayFrom") is not None else method),
            session_id=params.get("sessionId"),
            restore_request_id=request_id,
            owner=owner,
        )
        result = {}
        config_options = worker_reply.get("configOptions")
        if config_options:
            result["configOptions"] = config_options
        updates = worker_reply.get("lokiUpdates")
        if updates:
            result["lokiUpdates"] = updates
        return result

    async def list_sessions(self, params: dict) -> dict:
        requested = params.get("cwd")
        if requested is not None:
            if (not isinstance(requested, str)
                    or not os.path.isabs(requested)):
                raise acps.TransportError(
                    "session/list cwd must be an absolute path",
                    code=acps.INVALID_PARAMS,
                )
        # The workspace selects the log directory. Saved shell_cwd is mutable
        # conversation metadata.
        root = (chat_log_dir_for(requested) if requested is not None
                else CHAT_LOG_DIR)
        # The same backend owns admission, reading and ordering for both fronts.
        # This adapter only projects protocol fields; it creates no worker/state.
        sessions = []
        for info in await savefiles.list_saved_sessions(root):
            session = {
                "sessionId": info['id'],
                "cwd": info['cwd'],
                "updatedAt": datetime.datetime.fromtimestamp(
                    info['mtime'], datetime.timezone.utc).isoformat(),
            }
            if info['preview']:
                # A display label, unlike cwd, may neutralize controls and lone
                # surrogates so untrusted history cannot break UTF-8 publication.
                session['title'] = texts.escape_terminal_text(info['preview'], multiline=False)
            sessions.append(session)
        return {"sessions": sessions}

    async def close_session(self, params: dict, owner=None) -> dict:
        session_id = params.get("sessionId")
        if owner is None:
            owner = self._sessions.get(session_id)
        if owner is None:
            raise acps.TransportError(
                f"unknown session {session_id!r}",
                code=acps.INVALID_PARAMS,
            )
        # EOF can cancel the close request itself; worker/delegation cleanup
        # must finish independently of whether its reply can still be delivered.
        await asyncio.shield(self._begin_close(owner))
        return {}

    async def forward_to_worker(
            self, method: str, params: dict,
            forwarded: asyncio.Event | None = None,
            request_id=None, owner=None):
        session_id = params.get("sessionId")
        if owner is None:
            owner = self._sessions.get(session_id)
        if owner is None or owner.state != "active":
            raise acps.TransportError(
                f"unknown session {session_id!r}",
                code=acps.INVALID_PARAMS,
            )
        self._check_owner(owner)
        channel = owner.channel
        if method == "session/cancel":
            # An in-flight model question belongs to the turn being
            # cancelled. Answer it "cancelled" and abandon the client
            # elicitation; a late client answer resolves no future.
            for task in list(owner.pending_asks):
                if not task.cancelling():
                    task.cancel()
        if method == "session/set_config_option":
            # A catalog endpoint decides where a static credential is sent.
            # The worker knows which pair a config value selects; the front
            # owns the client channel, so the approval is asked here and the
            # worker's own check then sees an approved pair.
            await self._approve_config_endpoint(
                channel, params, request_id, owner=owner)
        self._check_owner(owner)
        if self.protocol_version == 2 and method == "session/prompt":
            pending = self._v2_prompt_cancellations.get(request_id)
            if pending is not None and pending["cancelled"]:
                raise acps.TransportError("Request cancelled before insertion", code=-32800)
            return await channel.request(method, params, forwarded=forwarded, cancellation_id=request_id)
        return await channel.request(
            method, params, forwarded=forwarded)

    async def _approve_config_endpoint(
            self, channel, params: dict, request_id=None, *, owner) -> None:
        """Ask the client to approve a catalog endpoint+credential pair."""
        selection = await channel.request(
            "session/describe_config_selection", params)
        if not isinstance(selection, dict):
            raise acps.TransportError("selected request destinations are invalid")
        if not selection:
            return
        reference = authentications.CredentialRef.decode(selection.get("credential"))
        destinations = selection.get("destinations")
        missing = await self.credential_broker.unapproved_destinations(
            reference, destinations)
        self._check_owner(owner)
        if not missing:
            return
        if not self._client_supports_form_elicitation:
            raise acps.TransportError(
                "switching to this provider requires an ACP client with "
                "form elicitation support, so its endpoint can be approved",
                code=acps.INVALID_PARAMS,
            )
        facts = [("Credential", reference.encode())]
        facts.extend(("Request destination", destination) for destination in destinations)
        result = await self._request_client("elicitation/create", {
            "requestId": (
                request_id if request_id is not None
                else f"approve-endpoint-{channel.session_id}"),
            "mode": "form",
            "message": (
                "Send this credential to this endpoint?\n"
                + "\n".join(
                    f"{label}: {json.dumps(value, ensure_ascii=True)}"
                    for label, value in facts)),
            "requestedSchema": {
                "type": "object",
                "properties": {
                    "approve": {
                        "type": "boolean",
                        "title": "Use this endpoint and credential",
                        "description": (
                            "Approve sending the named credential to the "
                            "named endpoint for this provider."),
                        "default": False,
                    },
                },
                "required": ["approve"],
            },
        }, owner=owner)
        content = (
            result.get("content")
            if isinstance(result, dict) and result.get("action") == "accept"
            else None
        )
        if not (isinstance(content, dict) and content.get("approve") is True):
            raise acps.TransportError(
                "the provider endpoint was not approved",
                code=acps.INVALID_PARAMS,
            )
        # Storage may wait for another supervisor's transaction. Recheck this
        # owner after that wait, with no yield between the check and publication.
        await self.credential_broker.approve_destinations(
            reference, destinations, before_commit=lambda: self._check_owner(owner))
