"""Negotiated ACP dialects, insertion ownership, and real v2 wire journeys."""

import asyncio
import contextlib
import copy
import io
import json
import os
import tempfile
import unittest
from unittest import mock

import test_acps as fixtures
from loki_entrypoints import child_environment, configure_container
from loki_agent import acp, acp_events, acp_worker, acps, compactions, formats, savefiles
from loki_agent.credentials import CredentialStore
from loki_agent.sessions import Session
from process_lifecycle_fixtures import observe_fixture
from settings_fixtures import write_user_settings


setUpModule = fixtures.setUpModule


class NegotiationTests(unittest.IsolatedAsyncioTestCase):
    async def test_v1_notices_require_an_object_independent_of_compaction(self):
        front = acp.Front(None, mock.Mock(), CredentialStore({}))
        self.addAsyncCleanup(front.shutdown)
        for value in [{}, None, True, False, [], "yes"]:
            with self.subTest(value=value):
                front.initialize({"protocolVersion": 1, "clientCapabilities": {
                    "session": {"notices": value, "compaction": {}}}})
                self.assertEqual(front._client_supports_notices, isinstance(value, dict))
                self.assertTrue(front._client_supports_compaction)
        front.initialize({"protocolVersion": 1})
        self.assertFalse(front._client_supports_notices)

    async def test_selected_dialect_and_failed_reinitialization_preserve_live_capabilities(self):
        front = acp.Front(None, mock.Mock(), CredentialStore({}))
        self.addAsyncCleanup(front.shutdown)
        result = front.initialize({"protocolVersion": 2, "info": {"name": "client", "version": "test"},
                                   "capabilities": {"elicitation": {"form": {}}}})
        self.assertEqual(result["protocolVersion"], 2)
        self.assertEqual(result["capabilities"], {"session": {}})
        self.assertIn("info", result)
        self.assertNotIn("agentCapabilities", result)
        self.assertTrue(front._client_supports_form_elicitation)
        self.assertTrue(front._client_supports_compaction)
        for info in [None, {}, {"name": "client"}, {"name": "client", "version": 1}]:
            with self.subTest(info=info), self.assertRaises(acps.TransportError) as invalid:
                front.initialize({"protocolVersion": 2, "info": info})
            self.assertEqual(invalid.exception.code, acps.INVALID_PARAMS)
            self.assertEqual(front.protocol_version, 2)
            self.assertTrue(front._client_supports_form_elicitation)
        # Unknown future-version fields cannot prevent a valid downgrade.
        self.assertEqual(front.initialize({"protocolVersion": 3, "info": []})["protocolVersion"], 2)
        result = front.initialize({"protocolVersion": 1})
        self.assertIn("agentInfo", result)
        self.assertNotIn("info", result)
        self.assertFalse(front._client_supports_compaction)

    async def test_wire_requires_initialization_and_rejects_invalid_v2_controls_before_dispatch(self):
        messages = []
        front = acp.Front(None, messages.append, CredentialStore({}))
        source = fixtures._FrontInput(front)
        self.addAsyncCleanup(source.close)
        with mock.patch.object(front.credential_supervisor, "delegate", new=mock.AsyncMock()) as delegate:
            await source.send(acps.request(1, "session/new", {"cwd": os.getcwd()}))
            self.assertEqual(messages[-1]["error"]["code"], acps.INVALID_REQUEST)
            delegate.assert_not_awaited()
            await source.send(acps.request(2, "initialize", {
                "protocolVersion": 2, "info": {"name": "client", "version": "test"}}))
            for identifier, method, params, code in [
                (None, "session/new", {}, acps.INVALID_REQUEST),
                (3, "session/load", {}, acps.METHOD_NOT_FOUND),
                (4, "session/resume", {"replayFrom": {"type": "unknown"}}, acps.INVALID_PARAMS),
                (5, "session/set_config_option", {"type": "boolean", "value": True}, acps.INVALID_PARAMS),
                (6, "session/prompt", {"sessionId": "unknown"}, -32002),
            ]:
                await source.send(acps.request(identifier, method, params))
                self.assertEqual(messages[-1]["error"]["code"], code)
            self.assertFalse(front._sessions)
            delegate.assert_not_awaited()
        await source.finish()


class FrontCancellationTests(unittest.IsolatedAsyncioTestCase):
    async def test_keyed_waiters_share_insertion_failure_or_withdrawal_but_not_other_sessions(self):
        messages = []
        front = acp.Front(None, messages.append, CredentialStore({}))
        self.addAsyncCleanup(front.shutdown)
        front.initialize({"protocolVersion": 2, "info": {"name": "client", "version": "test"}})
        owners = []
        for name in ["one", "two"]:
            owner = front._reserve_session(name)
            owner.state = "active"
            owner.channel = mock.Mock(_closed=False, process=mock.Mock(returncode=None), close=mock.AsyncMock(),
                                      request=mock.AsyncMock(return_value={"messageId": name}))
            owners.append(owner)
        first, second = owners
        gate = first.forwarded
        gate.clear()

        def submit(identifier, name="one"):
            front.handle(acps.request(identifier, "session/prompt", {
                "sessionId": name, "idempotencyKey": "one-submission", "prompt": [{"type": "text", "text": "/compact"}]}))

        submit(1)
        submit(2)
        submit(3, "two")
        front.handle(acps.notification("$/cancel_request", {"requestId": 2}))
        submit(4)
        submit(5)
        gate.set()
        await asyncio.gather(*list(front._tasks))
        self.assertEqual(len(messages), 5)
        replies = {message["id"]: message for message in messages}
        for identifier in [1, 2]:
            self.assertEqual(replies[identifier]["error"]["code"], -32800)
        self.assertEqual(replies[3]["result"], {"messageId": "two"})
        for identifier in [4, 5]:
            self.assertEqual(replies[identifier]["result"], {"messageId": "one"})
        first.channel.request.assert_awaited_once()
        second.channel.request.assert_awaited_once()
        self.assertFalse(front._v2_prompt_cancellations)

    async def test_withdrawal_and_session_cancel_reject_only_matching_uninserted_prompts(self):
        for method in ["$/cancel_request", "session/cancel"]:
            with self.subTest(method=method):
                messages = []
                front = acp.Front(None, messages.append, CredentialStore({}))
                self.addAsyncCleanup(front.shutdown)
                front.initialize({"protocolVersion": 2, "info": {"name": "client", "version": "test"}})
                owners = []
                for name in ["one", "two"]:
                    owner = front._reserve_session(name)
                    owner.state = "active"

                    async def request(method, params, forwarded=None, **options):
                        if forwarded is not None:
                            forwarded.set()
                        return {"messageId": params["sessionId"]} if method == "session/prompt" else {}

                    owner.channel = mock.Mock(_closed=False, process=mock.Mock(returncode=None),
                                              request=mock.AsyncMock(side_effect=request), close=mock.AsyncMock())
                    owner.forwarded.clear()
                    owners.append((owner, owner.forwarded))
                for identifier, name in [(1, "one"), (2, "two")]:
                    front.handle(acps.request(identifier, "session/prompt", {
                        "sessionId": name, "prompt": [{"type": "text", "text": "work"}]}))
                front.handle(acps.notification(method, {"requestId": 1} if method == "$/cancel_request" else {"sessionId": "one"}))
                for owner, blocked in owners:
                    blocked.set()
                await asyncio.gather(*list(front._tasks))
                replies = {message["id"]: message for message in messages if "id" in message}
                self.assertEqual(replies[1]["error"]["code"], -32800)
                self.assertEqual(replies[2]["result"], {"messageId": "two"})
                front.handle(acps.request(3, "session/prompt", {
                    "sessionId": "one", "prompt": [{"type": "text", "text": "later"}]}))
                await asyncio.gather(*list(front._tasks))
                self.assertEqual(messages[-1]["result"], {"messageId": "one"})
                self.assertFalse(front._v2_prompt_cancellations)
                await front.shutdown()


class InsertionReplyTests(unittest.IsolatedAsyncioTestCase):
    def connect(self, version=2):
        messages = []
        front = acp.Front(None, messages.append, CredentialStore({}))
        front.initialize({'protocolVersion': version, 'info': {'name': 'client', 'version': 'test'}})
        source = fixtures._FrontInput(front)
        self.addAsyncCleanup(source.close)
        return front, source, messages

    def attach(self, front, name):
        session = Session()
        self.addAsyncCleanup(session.close_state)
        process = fixtures._LocalWorkerProcess(session, name, lambda message: None)
        process.worker.protocol_version = front.protocol_version
        owner = front._reserve_session(name)
        owner.state = 'active'
        owner.channel = acp.WorkerChannel(name, process, front.write)
        owner.channel._reader_task.add_done_callback(lambda task: front._worker_finished(owner, task))
        return process

    def prompt(self, identifier, text='/pwd', **options):
        return acps.request(identifier, 'session/prompt', {
            'sessionId': 'one', 'prompt': [{'type': 'text', 'text': text}], **options})

    async def test_saved_insertion_with_lost_reply_ends_connection_without_rejecting_either_retry(self):
        from loki_agent import loki

        front, source, messages = self.connect()
        process = self.attach(front, 'one')
        other = self.attach(front, 'two')
        session = process.worker.session
        self.enterContext(mock.patch.object(loki, '_DEFAULT_SESSION', session))
        with tempfile.NamedTemporaryFile(dir=self.enterContext(tempfile.TemporaryDirectory())) as log:
            session.chat_log_path = log.name
        # Hold the decision inside the worker. Lose its whole outbound stream
        # after publication, not just an echo or a later foreground update.
        decisions = []
        process.worker._write = decisions.append
        await source.send_many(self.prompt(7, 'work', idempotencyKey='same'), self.prompt(8, 'work', idempotencyKey='same'))
        await front._sessions['one'].forwarded.wait()
        saved = savefiles.read_chat_log_snapshot(log.name)
        message_id = next(packet['result']['messageId'] for packet in decisions if 'result' in packet)
        saved_ids = [record['messageId'] for record in saved.state.get('acp_unconsumed', [])]
        saved_ids.extend(formats._protocol_fields(event, 'loki')['acp_message_id']
                         for event in saved.events if event.get('role') == 'user')
        self.assertEqual(saved_ids, [message_id])
        self.assertEqual(process.methods, ['session/prompt'])
        await source.send(acps.notification('$/cancel_request', {'requestId': 8}))
        pending = list(front._sessions['one'].tasks)
        process.close()
        await asyncio.gather(*pending)
        self.assertEqual(messages, [])
        # Input is still open. Leaving unanswered RPCs on a live connection
        # would strand the editor. The existing front shutdown must join both.
        with self.assertRaises(acp.PromptReplyLost):
            await source.task
        self.assertTrue(other.finished.is_set())
        self.assertFalse(front._sessions)
        self.assertFalse(front._v2_prompt_cancellations)
        self.assertEqual(messages, [])

    async def test_close_during_drain_cannot_reject_an_unanswered_live_only_prompt(self):
        front, source, messages = self.connect()
        process = self.attach(front, 'one')
        drain = process.drain
        entered = asyncio.Event()

        async def hold():
            await drain()
            entered.set()
            await asyncio.Future()

        process.worker._write = lambda packet: None
        process.drain = hold
        await source.send(self.prompt(10))
        await observe_fixture(entered.wait(), source.task)
        pending = list(front._sessions['one'].tasks)
        await source.send(acps.request(11, 'session/close', {'sessionId': 'one'}))
        await asyncio.gather(*pending)
        self.assertFalse([packet for packet in messages if packet.get('id') == 10])
        with self.assertRaises(acp.PromptReplyLost):
            await source.task
        self.assertFalse(front._sessions)

    async def test_worker_decision_survives_a_broken_drain_and_immediate_exit(self):
        for text in ['/pwd', '']:
            with self.subTest(text=text):
                front, source, messages = self.connect()
                process = self.attach(front, 'one')
                drain = process.drain

                async def fail_after_delivery():
                    await drain()
                    process.close()
                    raise BrokenPipeError('lost pipe after delivery')

                process.drain = fail_after_delivery
                front.handle(self.prompt(3, text))
                await asyncio.gather(*list(front._sessions['one'].tasks))
                replies = [packet for packet in messages if packet.get('id') == 3]
                self.assertEqual(len(replies), 1)
                if text:
                    self.assertIn('messageId', replies[0]['result'])
                else:
                    self.assertEqual(replies[0]['error']['code'], acps.INVALID_PARAMS)
                await source.finish()

    async def test_invalid_worker_reply_is_not_an_insertion_decision(self):
        for fields in [{'result': {}}, {'error': None},
                       {'result': {'messageId': 'one'}, 'error': {'code': -32800, 'message': 'cancelled'}}]:
            with self.subTest(fields=fields):
                front, source, messages = self.connect()
                process = self.attach(front, 'one')

                def corrupt(packet):
                    if 'result' in packet:
                        process.stdout.feed_data(acps.encode_message({'jsonrpc': '2.0', 'id': packet['id'], **fields}))

                process.worker._write = corrupt
                front.handle(self.prompt(7))
                await asyncio.gather(*list(front._sessions['one'].tasks))
                self.assertEqual(messages, [])
                with self.assertRaises(acp.PromptReplyLost):
                    await source.task
                self.assertTrue(process.finished.is_set())

    async def test_delivery_failure_halfway_through_joined_replies_cannot_reverse_success(self):
        front, source, messages = self.connect()
        self.attach(front, 'one')

        def fail_second(packet):
            if packet.get('id') == 8 and 'result' in packet:
                raise BrokenPipeError('lost client')
            messages.append(packet)

        front._write = fail_second
        for identifier in [7, 8]:
            front.handle(self.prompt(identifier, idempotencyKey='same'))
        await asyncio.gather(*list(front._sessions['one'].tasks))
        replies = [packet for packet in messages if 'id' in packet]
        self.assertEqual([packet['id'] for packet in replies], [7])
        self.assertIn('messageId', replies[0]['result'])
        with self.assertRaises(acp.PromptReplyLost):
            await source.task

    async def test_unforwarded_v2_and_lost_v1_requests_still_fail_locally(self):
        for version in [1, 2]:
            with self.subTest(version=version):
                front, source, messages = self.connect(version)
                process = self.attach(front, 'one')
                other = self.attach(front, 'two')
                process.worker._write = lambda packet: None
                if version == 2:
                    process.close()
                    await process.wait()
                front.handle(self.prompt(7))
                if version == 1:
                    await front._sessions['one'].forwarded.wait()
                    process.close()
                await asyncio.gather(*list(front._tasks), return_exceptions=True)
                self.assertEqual([m.get('id') for m in messages if 'error' in m], [7])
                self.assertEqual(process.methods, ['session/prompt'] if version == 1 else [])
                self.assertFalse(other.finished.is_set())
                await source.finish()


class EventIdentityTests(unittest.TestCase):
    def test_stream_ids_follow_message_boundaries_and_completed_tools_are_explicit(self):
        state = {}

        def update(event):
            packets = acp_events.map_event("s", event, state, protocol_version=2)
            return acp_events.update_v2(packets[0]["update"]) if packets else None

        update({"type": "assistant_start"})
        first = update({"type": "assistant_delta", "content": "one"})
        self.assertEqual(first["messageId"], update({"type": "assistant_delta", "content": "two"})["messageId"])
        update({"type": "assistant_end"})
        update({"type": "assistant_start"})
        self.assertNotEqual(first["messageId"], update({"type": "assistant_delta", "content": "next"})["messageId"])
        update({"type": "reasoning_start"})
        thought = update({"type": "reasoning_delta", "text": "think"})
        self.assertEqual(thought["messageId"], update({"type": "reasoning_delta", "text": "more"})["messageId"])
        update({"type": "reasoning_start"})
        self.assertNotEqual(thought["messageId"], update({"type": "reasoning_delta", "text": "new"})["messageId"])
        started = update({"type": "tool_call", "name": "Read", "call_id": "call"})
        completed = update({"type": "tool_result", "call_id": "call", "content": "read"})
        self.assertEqual(started["sessionUpdate"], "tool_call_update")
        self.assertEqual(completed["status"], "completed")
        self.assertEqual(started["toolCallId"], completed["toolCallId"])

    def test_dialect_projection_does_not_mutate_shared_facts(self):
        options = [{"id": "model", "options": [{"group": "models", "options": []}]}]
        original = copy.deepcopy(options)
        projected = acp_events.config_options_v2(options)
        self.assertEqual(projected, [{"configId": "model", "options": [{"groupId": "models", "options": []}]}])
        self.assertEqual(options, original)
        plan = acp_events.update_v2(acp_events.plan("s", [])["update"])
        self.assertEqual(plan, {"sessionUpdate": "plan_update", "plan": {
            "type": "items", "planId": "loki-plan", "entries": []}})
        commands = [{"name": "compact", "description": "Compact", "input": {"hint": "text"}}]
        self.assertNotIn("type", commands[0])
        self.assertEqual(acp_events.commands_v2(commands)[0]["input"]["type"], "text")
        self.assertNotIn("type", commands[0]["input"])


class ReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_notices_only_reach_a_live_client_and_delivery_is_best_effort(self):
        session = Session()
        self.addAsyncCleanup(session.close_state)
        packets = []
        worker = acp_worker.Worker(session, packets.append)
        worker.protocol_version = 2
        worker._pending_open = acp_worker.PendingSessionOpen(None, acp_worker._UNCHANGED, 'session/new')
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            session.report('Before approval')
            worker.commit_open()
            session.report('Provider:', 'one\x1b\u2028two', severity='warning')
            with mock.patch.object(worker, 'write', side_effect=BrokenPipeError()):
                session.report('Save warning:', 'one\ntwo', severity='warning')
            await worker.close()
            session.report('After close')
        updates = [packet['params']['update'] for packet in packets]
        self.assertEqual([u['sessionUpdate'] for u in updates], ['state_update', 'notice'])
        self.assertEqual(updates[-1], {'sessionUpdate': 'notice', 'severity': 'warning',
                                       'title': 'Provider:', 'description': r'one^[\u2028two'})
        self.assertEqual(errors.getvalue(), 'Before approval\nSave warning: one\nSave warning: two\nAfter close\n')
        self.assertEqual(session.transcript_items, [])

    async def test_v2_only_marks_successful_requested_replay_before_current_state(self):
        session = Session()
        self.addAsyncCleanup(session.close_state)
        packets = []
        worker = acp_worker.Worker(session, packets.append)
        worker.protocol_version = 2
        for method in ["session/new", "session/resume", "session/load"]:
            packets.clear()
            worker._pending_open = acp_worker.PendingSessionOpen(None, acp_worker._UNCHANGED, method)
            worker.commit_open()
            expected = ["replay_complete", "state_update"] if method == "session/load" else ["state_update"]
            self.assertEqual([p["params"]["update"]["sessionUpdate"] for p in packets], expected)
        packets.clear()
        worker._pending_open = acp_worker.PendingSessionOpen(None, acp_worker._UNCHANGED, "session/load")
        with mock.patch.object(worker, "_replay_transcript", side_effect=OSError("failed replay")):
            with self.assertRaises(OSError):
                worker.commit_open()
        self.assertFalse(packets)


class ChannelInsertionTests(unittest.IsolatedAsyncioTestCase):
    async def test_command_failures_and_missing_model_are_not_speech_or_optional_notices(self):
        for version in [1, 2]:
            session = Session()
            self.addAsyncCleanup(session.close_state)
            messages = []
            worker = acp_worker.Worker(session, messages.append)
            self.addAsyncCleanup(worker.close)
            worker.protocol_version = version
            worker.can_report_notices = True
            with mock.patch.object(acp_worker.loki, '_DEFAULT_SESSION', session):
                for text, reason in [["/compact extra", "Usage: /compact"], ["/account unknown", "No such account control"],
                                     ["/image", "image:"], ["/cd /no/such/folder", "no such directory"],
                                     ["ordinary prompt", "No model selected"]]:
                    with self.subTest(version=version, text=text):
                        messages.clear()
                        await worker.handle(acps.request(1, "session/prompt", {"prompt": [formats.text_block(text)]}))
                        if version == 2:
                            await worker._prompt_task
                        replies = [packet for packet in messages if packet.get("id") == 1]
                        updates = [packet["params"]["update"] for packet in messages if "method" in packet]
                        self.assertEqual(len(replies), 1)
                        self.assertFalse(any(u["sessionUpdate"] in ["notice", "agent_message_chunk", "agent_message"] for u in updates))
                        if version == 1:
                            self.assertIn(reason, replies[0]["error"]["message"])
                        else:
                            self.assertEqual(list(replies[0]["result"]), ["messageId"])
                            idle = [u for u in updates if u.get("state") == "idle"]
                            self.assertEqual([u["stopReason"] for u in idle], ["error"])
                            self.assertIn(reason, idle[0]["error"]["message"])
                        if text.startswith("/"):
                            self.assertEqual(session.transcript_items, [])

    async def test_v2_keys_are_validated_and_only_consumed_at_insertion(self):
        session = Session()
        self.addAsyncCleanup(session.close_state)
        messages = []
        worker = acp_worker.Worker(session, messages.append)
        worker.protocol_version = 2
        self.addAsyncCleanup(worker.close)

        async def submit(identifier, key, text="/pwd"):
            await worker.handle(acps.request(identifier, "session/prompt", {
                "idempotencyKey": key, "prompt": [{"type": "text", "text": text}]}))
            return next(m for m in messages if m.get("id") == identifier)

        for index, key in enumerate(["", "x" * 256, True, 123, [], {}, "\ud800"]):
            self.assertEqual((await submit(index, key))["error"]["code"], acps.INVALID_PARAMS)
        self.assertEqual((await submit(7, "A", ""))["error"]["code"], acps.INVALID_PARAMS)
        self.assertFalse(any("method" in packet for packet in messages))
        first = await submit(8, "A")
        retry = await submit(9, "A")
        self.assertEqual(first["result"], retry["result"])
        for index, key in enumerate(["a", "😃" * 255, None, None], 10):
            await submit(index, key)
        self.assertEqual(len({packet["result"]["messageId"] for packet in messages if "result" in packet}), 5)
        await worker._prompt_task
        self.assertEqual(sum(m.get("params", {}).get("update", {}).get("sessionUpdate") == "user_message_chunk"
                             for m in messages), 5)

    async def test_cancelled_execution_keeps_its_live_only_compact_insertion(self):
        session = Session()
        self.addAsyncCleanup(session.close_state)
        messages = []
        worker = acp_worker.Worker(session, messages.append)
        worker.protocol_version = 2
        self.addAsyncCleanup(worker.close)
        params = {"idempotencyKey": "compact-once", "prompt": [{"type": "text", "text": "/compact"}]}
        await worker.handle(acps.request(1, "session/prompt", params))
        first = next(packet["result"] for packet in messages if packet.get("id") == 1)
        await worker.dispatch("session/cancel", {})
        await worker._prompt_task
        self.assertEqual(messages[-1]["params"]["update"]["stopReason"], "cancelled")
        messages.clear()
        await worker.handle(acps.request(2, "session/prompt", params))
        self.assertEqual(messages, [acps.response(2, first)])

    async def test_close_before_foreground_task_starts_publishes_idle_cancelled(self):
        session = Session()
        self.addAsyncCleanup(session.close_state)
        messages = []
        worker = acp_worker.Worker(session, messages.append)
        worker.protocol_version = 2
        await worker.handle(acps.request(1, "session/prompt", {
            "prompt": [{"type": "text", "text": "/compact"}]}))
        await worker.close()
        updates = [message["params"]["update"] for message in messages if message.get("method") == "session/update"]
        self.assertEqual(updates[-1], {"sessionUpdate": "state_update", "state": "idle", "stopReason": "cancelled"})
        self.assertEqual(len([message for message in messages if "result" in message]), 1)
        self.assertIsNone(worker.compaction_requests.pending)

    async def test_provider_error_codes_do_not_replace_jsonrpc_error_codes(self):
        from loki_agent import protocols
        session = Session()
        self.addAsyncCleanup(session.close_state)
        messages = []
        worker = acp_worker.Worker(session, messages.append)
        worker.protocol_version = 2
        error = protocols.ResponseApiError("Try another node", code="cluster_unavailable")
        worker._state("idle", stop_reason="error", error=error)
        self.assertEqual(messages[-1]["params"]["update"]["error"], {
            "code": acps.INTERNAL_ERROR, "message": "Try another node"})

    def channel(self):
        session = Session()
        self.addAsyncCleanup(session.close_state)
        process = fixtures._LocalWorkerProcess(session, "insertion", lambda message: None)
        process.worker.protocol_version = 2
        channel = acp.WorkerChannel("insertion", process, lambda message: None)
        self.addAsyncCleanup(channel.close)
        return channel

    async def test_withdrawal_while_waiting_to_write_never_inserts(self):
        channel = self.channel()
        await channel._write_lock.acquire()
        entered = asyncio.Event()

        async def send():
            entered.set()
            return await channel.request("session/prompt", {"prompt": [{"type": "text", "text": "/pwd"}]}, cancellation_id=7)

        task = asyncio.create_task(send())
        try:
            await observe_fixture(entered.wait(), task)
            channel.cancel_prompt(7)
        finally:
            channel._write_lock.release()
        with self.assertRaises(acps.TransportError) as cancelled:
            await task
        self.assertEqual(cancelled.exception.code, -32800)
        self.assertEqual(channel.process.methods, [])
        self.assertFalse(channel._cancellable_prompts)

    async def test_close_during_drain_preserves_inserted_prompt_ack(self):
        channel = self.channel()
        process = channel.process
        entered, release = asyncio.Event(), asyncio.Event()
        drain = process.drain

        async def held_drain():
            await drain()
            entered.set()
            await release.wait()

        with mock.patch.object(process, "drain", new=held_drain):
            task = asyncio.create_task(channel.request("session/prompt", {
                "prompt": [{"type": "text", "text": "/pwd"}]}, cancellation_id=7))
            try:
                await observe_fixture(entered.wait(), task)
                process.close()
                task.cancel()
                reply = await task
                self.assertIsInstance(reply["messageId"], str)
                self.assertNotIn("stopReason", reply)
            finally:
                release.set()
                await asyncio.gather(task, return_exceptions=True)
        self.assertFalse(channel._cancellable_prompts)


class WireV2Tests(fixtures._ACPFrontFixture, unittest.IsolatedAsyncioTestCase):
    async def _idle(self, front, preceding):
        seen = list(preceding)
        while True:
            for message in seen:
                update = message.get("params", {}).get("update", {})
                if update.get("sessionUpdate") == "state_update" and update.get("state") == "idle" and "stopReason" in update:
                    return update, seen
            line = await front.stdout.readline()
            self.assertTrue(line, "front exited before idle")
            seen.append(json.loads(line))

    async def _automatic_queue(self, version, *, failure):
        workspace = self.enterContext(tempfile.TemporaryDirectory())
        config = self.enterContext(tempfile.TemporaryDirectory())
        state = self.enterContext(tempfile.TemporaryDirectory())
        write_user_settings(config, "[compaction]\nauto_threshold_percent = 73\n")
        started, release = asyncio.Event(), asyncio.Event()
        answer = "completed A " * 100

        async def respond(request):
            if len(requests) == 1:
                return {"role": "assistant", "content": answer}
            if len(requests) == 2:
                started.set()
                await release.wait()
                return {"role": "assistant", "content": "incomplete" if failure else "<summary>finished A</summary>"}
            return {"role": "assistant", "content": "next answer"}

        endpoint, requests, _ = await self._provider(respond, usage={"prompt_tokens": 700, "completion_tokens": 30})
        env = child_environment(HOME=workspace, PATH=os.environ.get("PATH", ""), TERM="dumb",
                                XDG_CONFIG_HOME=config, XDG_STATE_HOME=state, LOKI_CONTEXT_WINDOW="1000",
                                LOKI_PROVIDER=formats.OPENAI_CHAT, LOKI_API_BASE=endpoint, LOKI_MODEL="workflow-model")
        configure_container(env, workspace)
        front, diagnostics = await self._front(env, workspace, cleanup=self.addAsyncCleanup)
        init = {"protocolVersion": version, "info": {"name": "fifo", "version": "test"}}
        if version == 1:
            init["clientCapabilities"] = {"session": {"notices": {}}}
        await self._request(front, 1, "initialize", init)
        opened, _ = await self._request(front, 2, "session/new", {"cwd": workspace})
        session_id = opened["sessionId"]

        def params(text):
            return {"sessionId": session_id, "prompt": [{"type": "text", "text": text}]}

        async def collect():
            packets = []
            idle_count = 0
            while True:
                line = await front.stdout.readline()
                self.assertTrue(line, "front exited before finishing the queue")
                packet = json.loads(line)
                packets.append(packet)
                self.assertNotIn("error", packet, packet)
                if "id" in packet:
                    if version == 1:
                        # agent-shell with merging disabled releases B and C
                        # immediately on each preceding successful response.
                        self.assertTrue(release.is_set(), "v1 released its queue before compaction settled")
                        self.assertEqual(packet["result"]["stopReason"], "end_turn")
                        if packet["id"] == 5:
                            return packets
                        next_id = packet["id"] + 1
                        front.stdin.write(acps.encode_message(acps.request(next_id, "session/prompt", params("B" if next_id == 4 else "C"))))
                        await front.stdin.drain()
                    elif packet["id"] == 5:
                        queued.set()
                update = packet.get("params", {}).get("update", {})
                if update.get("state") == "idle" and "stopReason" in update:
                    self.assertTrue(release.is_set(), "v2 reported idle during compaction")
                    self.assertEqual(update["stopReason"], "end_turn", update)
                    idle_count += 1
                    if idle_count == 3:
                        return packets

        queued = asyncio.Event()
        reader = asyncio.create_task(collect())
        try:
            front.stdin.write(acps.encode_message(acps.request(3, "session/prompt", params("A"))))
            await front.stdin.drain()
            await observe_fixture(started.wait(), reader)
            if version == 2:
                for identifier, text in [(4, "B"), (5, "C")]:
                    front.stdin.write(acps.encode_message(acps.request(identifier, "session/prompt", params(text))))
                await front.stdin.drain()
                await observe_fixture(queued.wait(), reader)
            self.assertEqual(len(requests), 2)
            release.set()
            packets = await reader
        finally:
            release.set()
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
        await self._finish(front, diagnostics, session_id)
        self.assertEqual(sorted(p["id"] for p in packets if "id" in p), [3, 4, 5])
        self.assertEqual(len(requests), 4)
        self.assertEqual([r["messages"][-1]["content"] for r in requests[2:]], ["B", "C"])
        self.assertEqual(requests[1]["tools"], requests[0]["tools"])
        self.assertEqual(requests[1]["messages"][:-2], requests[0]["messages"])
        self.assertEqual(requests[1]["messages"][-1], {"role": "user", "content": compactions.SUMMARY_PROMPT})
        self.assertEqual(answer in json.dumps(requests[2]), failure)
        updates = [p["params"]["update"] for p in packets if p.get("method") == "session/update"]
        if version == 1:
            text = "".join(u["content"]["text"] for u in updates if u["sessionUpdate"] == "agent_message_chunk")
            notices = [u for u in updates if u["sessionUpdate"] == "notice"]
            self.assertEqual(notices[0], {"sessionUpdate": "notice", "severity": "info",
                                          "title": "Auto-compacting context at 73%"})
            self.assertNotIn("Auto-compacting", text)
            self.assertNotIn("Context compaction failed", text)
            if failure:
                self.assertEqual(notices[-1]["severity"], "warning")
                self.assertIn("Context compaction failed", notices[-1]["title"])
            else:
                self.assertIn("finished A", text)
        else:
            self.assertEqual([u["status"] for u in updates if u["sessionUpdate"] == "compaction_update"],
                             ["in_progress", "failed" if failure else "completed"])
            self.assertEqual([u["content"]["text"] for u in updates if u["sessionUpdate"] == "user_message_chunk"], ["A", "B", "C"])

    async def test_automatic_compaction_keeps_v1_client_queue_moving(self):
        for failure in [False, True]:
            with self.subTest(failure=failure):
                await self._automatic_queue(1, failure=failure)

    async def test_automatic_compaction_serializes_v2_queue(self):
        for failure in [False, True]:
            with self.subTest(failure=failure):
                await self._automatic_queue(2, failure=failure)

    async def test_worker_uses_user_permission_not_saved_state_and_preserves_reasoning(self):
        workspace = self.enterContext(tempfile.TemporaryDirectory())
        config = self.enterContext(tempfile.TemporaryDirectory())
        state = self.enterContext(tempfile.TemporaryDirectory())
        write_user_settings(config, "[compaction]\nallow_opaque_checkpoints = true\n")
        reasoning = {"type": "reasoning", "summary": [], "encrypted_content": "reasoning-for-replay"}
        checkpoint = {"type": "compaction", "encrypted_content": "previous-checkpoint"}

        async def respond(request):
            if len(requests) == 1:
                return [reasoning, checkpoint]
            if len(requests) == 2:
                return [{"type": "compaction", "encrypted_content": "new-checkpoint"}]
            if len(requests) == 3:
                return [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "<summary>work done</summary>"}]}]
            return [reasoning, {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]}]

        endpoint, requests, _ = await self._provider(respond, protocol=formats.OPENAI_RESPONSES)
        env = child_environment(HOME=workspace, PATH=os.environ.get("PATH", ""), TERM="dumb",
                                XDG_CONFIG_HOME=config, XDG_STATE_HOME=state,
                                LOKI_PROVIDER=formats.OPENAI_RESPONSES, LOKI_API_BASE=endpoint, LOKI_MODEL="workflow-model")
        initialize = {"protocolVersion": 2, "info": {"name": "wire-test", "version": "test"}}
        configure_container(env, workspace)
        front, diagnostics = await self._front(env, workspace, cleanup=self.addAsyncCleanup)
        await self._request(front, 1, "initialize", initialize)
        opened, _ = await self._request(front, 2, "session/new", {"cwd": workspace})
        session_id = opened["sessionId"]

        async def prompt(process, identifier, text):
            _, preceding = await self._request(process, identifier, "session/prompt", {
                "sessionId": session_id, "prompt": [{"type": "text", "text": text}]})
            ended, _ = await self._idle(process, preceding)
            return ended

        self.assertEqual((await prompt(front, 3, "work"))["stopReason"], "end_turn")
        await self._finish(front, diagnostics, session_id)
        with os.scandir(workspace) as entries:
            storage = next(entry.path for entry in entries if entry.name == ".loki")
        with os.scandir(storage) as entries:
            chats = next(entry.path for entry in entries if entry.name == "chats")
        path = savefiles.saved_chat_log_path(chats, session_id)
        saved = savefiles.read_chat_log_snapshot(path)
        self.assertNotIn("allow_opaque_checkpoints", json.dumps(saved.state))
        self.assertTrue(formats.has_active_checkpoint(saved.events))
        # A customer opens the same project with a different user configuration.
        # Even forged settings in the project log must not enable new checkpoints.
        forged = {**saved.state, "allow_opaque_checkpoints": True, "compaction": {"allow_opaque_checkpoints": True}}
        with open(path, "w", encoding="utf-8") as stream:
            stream.write(savefiles.serialize_chat_log(saved.events, saved.todos, forged, toolsets=saved.toolsets))
        env["XDG_CONFIG_HOME"] = self.enterContext(tempfile.TemporaryDirectory())
        configure_container(env, workspace)
        resumed, diagnostics = await self._front(env, workspace, cleanup=self.addAsyncCleanup)
        await self._request(resumed, 1, "initialize", initialize)
        await self._request(resumed, 2, "session/resume", {"cwd": workspace, "sessionId": session_id})
        failed = await prompt(resumed, 3, "continue")
        self.assertEqual(failed["stopReason"], "error")
        self.assertIn("opaque compaction checkpoint", failed["error"]["message"])
        self.assertIn(reasoning, requests[1]["input"])
        self.assertIn(checkpoint, requests[1]["input"])
        self.assertEqual((await prompt(resumed, 4, "/compact"))["stopReason"], "end_turn")
        self.assertEqual((await prompt(resumed, 5, "next task"))["stopReason"], "end_turn")
        await self._finish(resumed, diagnostics, session_id)
        self.assertEqual(len(requests), 4)
        self.assertIn(checkpoint, requests[2]["input"])
        self.assertNotIn(checkpoint, requests[3]["input"])
        result = savefiles.read_chat_log_snapshot(path).events
        self.assertEqual(result[:len(saved.events)], saved.events)
        self.assertNotIn("new-checkpoint", json.dumps(result))
        self.assertIn({"type": "openai_reasoning", "value": reasoning}, result[-1]["items"])
        self.assertFalse(formats.has_active_checkpoint(result))
        self.assertEqual(formats.CompactionSummary.from_window(formats.active_events(result)).text, "work done")

    async def test_midturn_text_compaction_overflow_and_fresh_resume(self):
        workspace = self.enterContext(tempfile.TemporaryDirectory())
        config = self.enterContext(tempfile.TemporaryDirectory())
        state = self.enterContext(tempfile.TemporaryDirectory())
        sampling, release, inserted = asyncio.Event(), asyncio.Event(), asyncio.Event()
        prompt = compactions.SUMMARY_PROMPT
        summary = "Previously verified: the export is complete."
        old = "archived-only evidence " * 100

        async def respond(request):
            if len(requests) == 1:
                return {"role": "assistant", "content": old}
            if len(requests) == 2:
                sampling.set()
                await release.wait()
                return {"role": "assistant", "tool_calls": [{"id": "recent-call", "type": "function",
                        "function": {"name": "TodoRead", "arguments": "{}"}}]}
            if len(requests) == 3:
                return {"error": {"code": "context_length_exceeded", "message": "input too large"}}
            if len(requests) == 4:
                return {"role": "assistant", "content": f"<summary>{summary}</summary>"}
            return {"role": "assistant", "content": "ordinary answer"}

        endpoint, requests, _ = await self._provider(respond)
        env = child_environment(HOME=workspace, PATH=os.environ.get("PATH", ""), TERM="dumb",
                                XDG_CONFIG_HOME=config, XDG_STATE_HOME=state,
                                LOKI_PROVIDER=formats.OPENAI_CHAT, LOKI_API_BASE=endpoint, LOKI_MODEL="workflow-model")
        configure_container(env, workspace)
        initialize = {"protocolVersion": 2, "info": {"name": "wire-test", "version": "test"}}
        front, diagnostics = await self._front(env, workspace, cleanup=self.addAsyncCleanup)
        await self._request(front, 1, "initialize", initialize)
        opened, _ = await self._request(front, 2, "session/new", {"cwd": workspace})
        session_id = opened["sessionId"]

        async def turn(process, identifier, text):
            process.stdin.write(acps.encode_message(acps.request(identifier, "session/prompt", {
                "sessionId": session_id, "prompt": [{"type": "text", "text": text}]})))
            await process.stdin.drain()
            updates = []
            replies = {}
            while True:
                packet = json.loads(await process.stdout.readline())
                if "id" in packet:
                    replies[packet["id"]] = packet["result"]["messageId"]
                    if packet["id"] == 5:
                        inserted.set()
                    continue
                update = packet["params"]["update"]
                updates.append(update)
                if update.get("state") == "idle" and "stopReason" in update:
                    self.assertEqual(update["stopReason"], "end_turn", update)
                    return updates, replies

        await turn(front, 3, "check the export")
        work = asyncio.create_task(turn(front, 4, "continue work"))
        try:
            await observe_fixture(sampling.wait(), work)
            front.stdin.write(acps.encode_message(acps.request(5, "session/prompt", {
                "sessionId": session_id, "prompt": [{"type": "text", "text": "/compact"}]})))
            await front.stdin.drain()
            await observe_fixture(inserted.wait(), work)
        finally:
            release.set()
        live, replies = await work
        self.assertEqual(len(requests), 5)
        self.assertEqual([u["state"] for u in live if "state" in u], ["running", "idle"])
        self.assertEqual([u["content"]["text"] for u in live if u["sessionUpdate"] == "user_message_chunk"],
                         ["continue work", "/compact"])
        self.assertNotEqual(replies[4], replies[5])
        self.assertEqual(sum(u["sessionUpdate"] == "tool_call_update" and u.get("status") == "completed" for u in live), 1)
        progress = [u for u in live if u["sessionUpdate"] == "compaction_update"]
        self.assertEqual([u["status"] for u in progress], ["in_progress", "completed"])
        self.assertEqual(progress[0]["compactionId"], progress[1]["compactionId"])
        self.assertEqual(progress[1]["summary"], [{"type": "text", "text": summary}])
        # The shorter retry drops the entire tool batch, not the definitions
        # that preceded the conversation in the provider's cache.
        for request in requests[2:4]:
            self.assertEqual(request["tools"], requests[1]["tools"])
            self.assertEqual(request["messages"][-1], {"role": "user", "content": prompt})
            self.assertIn(old, json.dumps(request))
        self.assertEqual(requests[2]["messages"][-2]["tool_call_id"], "recent-call")
        self.assertNotIn("recent-call", json.dumps(requests[3]))
        self.assertNotIn("continue work", json.dumps(requests[3]))
        await self._finish(front, diagnostics, session_id)

        resumed, diagnostics = await self._front(env, workspace, cleanup=self.addAsyncCleanup)
        await self._request(resumed, 1, "initialize", initialize)
        _, history = await self._request(resumed, 2, "session/resume", {
            "sessionId": session_id, "cwd": workspace, "replayFrom": {"type": "start"}})
        replay = [packet["params"]["update"] for packet in history]
        self.assertEqual([u for u in replay if u["sessionUpdate"] == "compaction_update"], [progress[1]])
        for updates in [live, replay]:
            self.assertEqual(sum(block["text"].count(prompt) for u in updates if u["sessionUpdate"] == "agent_message"
                                 for block in u["content"] if block["type"] == "text"), 1)
        self.assertEqual(json.dumps(replay).count(summary), 1)
        self.assertEqual(replay[-2]["sessionUpdate"], "replay_complete")
        self.assertEqual(len(requests), 5)
        await turn(resumed, 3, "next task")
        await self._finish(resumed, diagnostics, session_id)
        self.assertEqual(len(requests), 6)
        for request in requests[4:]:
            body = json.dumps(request["messages"])
            self.assertEqual(body.count(summary), 1)
            self.assertNotIn(json.dumps(prompt), body)
            self.assertNotIn("archived-only", body)
            self.assertEqual(body.count("continue work"), 1)
            self.assertEqual(sum(m.get("tool_call_id") == "recent-call" for m in request["messages"]), 1)

    async def test_fresh_acp_process_sends_the_selected_checkpoint_not_the_archive(self):
        workspace = self.enterContext(tempfile.TemporaryDirectory())
        config = self.enterContext(tempfile.TemporaryDirectory())
        state = self.enterContext(tempfile.TemporaryDirectory())

        async def respond(_request):
            return [{"type": "message", "role": "assistant",
                     "content": [{"type": "output_text", "text": "archived assistant text"}]}]

        endpoint, requests, _ = await self._provider(respond, protocol=formats.OPENAI_RESPONSES)
        env = child_environment(HOME=workspace, PATH=os.environ.get("PATH", ""), TERM="dumb",
                                XDG_CONFIG_HOME=config, XDG_STATE_HOME=state,
                                LOKI_PROVIDER=formats.OPENAI_RESPONSES, LOKI_API_BASE=endpoint, LOKI_MODEL="workflow-model")
        configure_container(env, workspace)
        front, diagnostics = await self._front(env, workspace, cleanup=self.addAsyncCleanup)
        await self._request(front, 1, "initialize", {"protocolVersion": 1})
        opened, _ = await self._request(front, 2, "session/new", {"cwd": workspace})
        session_id = opened["sessionId"]
        first, _ = await self._request(front, 3, "session/prompt", {
            "sessionId": session_id, "prompt": [{"type": "text", "text": "retained user prompt"}]})
        self.assertEqual(first["stopReason"], "end_turn")
        await self._finish(front, diagnostics, session_id)

        # Use the exact entries the real writer created. The native service is
        # not called in this fixture: seed its result between worker lifetimes.
        with os.scandir(workspace) as entries:
            storage = next(entry.path for entry in entries if entry.name == ".loki")
        with os.scandir(storage) as entries:
            chats = next(entry.path for entry in entries if entry.name == "chats")
        path = savefiles.saved_chat_log_path(chats, session_id)
        saved = savefiles.read_chat_log_snapshot(path)
        original = next(event for event in saved.events if event["type"] == "model_response")
        encrypted = {"type": "compaction", "encrypted_content": "synthetic-opaque-checkpoint"}
        checkpoint = formats.model_response_event(formats.OPENAI_RESPONSES, [encrypted],
                                                  provider=original.get("provider"), endpoint=endpoint, model=original["model"])
        window = [event for event in saved.events if event["type"] == "message"] + [checkpoint]
        with open(path, "w", encoding="utf-8") as stream:
            stream.write(savefiles.serialize_chat_log(saved.events + [formats.context_replace_event(window)],
                                                      saved.todos, saved.state, toolsets=saved.toolsets))

        resumed, diagnostics = await self._front(env, workspace, cleanup=self.addAsyncCleanup)
        await self._request(resumed, 1, "initialize", {
            "protocolVersion": 1, "clientCapabilities": {"session": {"compaction": {}}}})
        _, history = await self._request(resumed, 2, "session/load", {"cwd": workspace, "sessionId": session_id})
        updates = [packet["params"]["update"] for packet in history if packet.get("method") == "session/update"]
        boundaries = [update for update in updates if update["sessionUpdate"] == "compaction_update"]
        self.assertEqual(len(boundaries), 1)
        self.assertEqual(boundaries[0]["status"], "completed")
        self.assertTrue(boundaries[0]["compactionId"])
        self.assertNotIn("replay_complete", [update["sessionUpdate"] for update in updates])
        self.assertNotIn("synthetic-opaque-checkpoint", json.dumps(history))
        result, _ = await self._request(resumed, 3, "session/prompt", {
            "sessionId": session_id, "prompt": [{"type": "text", "text": "continue the chat"}]})
        self.assertEqual(result["stopReason"], "end_turn")
        await self._finish(resumed, diagnostics, session_id)
        self.assertEqual(len(requests), 2)
        replay = requests[-1]["input"]
        self.assertEqual([item for item in replay if item["type"] == "compaction"], [encrypted])
        self.assertIn("retained user prompt", json.dumps(replay))
        self.assertNotIn("archived assistant text", json.dumps(replay))
        self.assertEqual(savefiles.read_chat_log_snapshot(path).events[:len(saved.events)], saved.events)

    async def test_real_entrypoint_ack_lifecycle_error_replay_and_v1_selection(self):
        workspace = self.enterContext(tempfile.TemporaryDirectory())
        config = self.enterContext(tempfile.TemporaryDirectory())
        state = self.enterContext(tempfile.TemporaryDirectory())
        env = child_environment(HOME=workspace, PATH=os.environ.get("PATH", ""), TERM="dumb",
                                XDG_CONFIG_HOME=config, XDG_STATE_HOME=state,
                                LOKI_PROVIDER="dummy", LOKI_API_BASE="http://dummy.invalid/v1", LOKI_MODEL="dummy")
        configure_container(env, workspace)
        front, diagnostics = await self._front(env, workspace, cleanup=self.addAsyncCleanup)
        initialized, _ = await self._request(front, 1, "initialize", {
            "protocolVersion": 2, "info": {"name": "wire-test", "version": "test"}, "capabilities": {}})
        self.assertEqual(initialized["protocolVersion"], 2)
        self.assertIn("capabilities", initialized)
        opened, _ = await self._request(front, 2, "session/new", {"cwd": workspace})
        session_id = opened["sessionId"]
        self.assertTrue(all("configId" in option and "id" not in option for option in opened["configOptions"]))
        self.assertTrue(all(command["type"] == "command" for command in opened["availableCommands"]))
        packets = []

        identifiers = []
        submissions = {}
        for request_id, text, reason in [(3, "/compact", "end_turn"), (4, "work", "end_turn"),
                                         (5, "/compact", "error"), (6, "after failure", "end_turn")]:
            submissions[request_id] = {"sessionId": session_id, "prompt": [{"type": "text", "text": text}],
                                       "idempotencyKey": f"private-key-{request_id}"}
            reply, preceding = await self._request(front, request_id, "session/prompt", submissions[request_id])
            self.assertEqual(list(reply), ["messageId"])
            identifiers.append(reply["messageId"])
            ended, seen = await self._idle(front, preceding)
            packets.extend(seen)
            self.assertEqual(ended["stopReason"], reason)
            if reason == "error":
                self.assertIn("error", ended)
            retry, extra = await self._request(front, 100 + request_id, "session/prompt", submissions[request_id])
            self.assertEqual(retry, reply)
            self.assertFalse(extra)
        self.assertNotIn("private-key-", json.dumps(packets))
        self.assertEqual(len(set(identifiers)), 4)
        live_users = {packet.get("params", {}).get("update", {}).get("messageId") for packet in packets
                      if packet.get("params", {}).get("update", {}).get("sessionUpdate") == "user_message_chunk"}
        self.assertEqual(live_users, set(identifiers))
        await self._request(front, 7, "session/close", {"sessionId": session_id})
        _, replay = await self._request(front, 8, "session/resume", {
            "sessionId": session_id, "cwd": workspace, "replayFrom": {"type": "start"}})
        replay_updates = [message.get("params", {}).get("update", {}) for message in replay]
        retained = [update for update in replay_updates if update.get("sessionUpdate") == "user_message"]
        self.assertEqual({update["messageId"] for update in retained}, {identifiers[1], identifiers[3]})
        self.assertTrue(all(update["content"] == [] for update in retained))
        self.assertEqual(replay_updates.count({"sessionUpdate": "replay_complete"}), 1)
        self.assertEqual(replay_updates[-2:], [{"sessionUpdate": "replay_complete"},
                                               {"sessionUpdate": "state_update", "state": "idle"}])
        self.assertNotIn("private-key-", json.dumps(replay))
        await self._finish(front, diagnostics, session_id)
        # No replay is requested on this new connection. The archived work
        # still identifies its retry, without an extra user echo or new turn.
        resumed, diagnostics = await self._front(env, workspace, cleanup=self.addAsyncCleanup)
        await self._request(resumed, 1, "initialize", {
            "protocolVersion": 2, "info": {"name": "wire-test", "version": "test"}})
        _, sync = await self._request(resumed, 2, "session/resume", {"sessionId": session_id, "cwd": workspace})
        self.assertEqual([message["params"]["update"]["sessionUpdate"] for message in sync], ["state_update"])
        reply, extra = await self._request(resumed, 3, "session/prompt", submissions[4])
        self.assertEqual(reply, {"messageId": identifiers[1]})
        self.assertTrue(all(packet["params"]["update"]["sessionUpdate"] == "plan_update" for packet in extra))
        await self._finish(resumed, diagnostics, session_id)
        # An unchanged v1 client never gets upgraded by the dual-version agent.
        v1, diagnostics = await self._front(env, workspace, cleanup=self.addAsyncCleanup)
        initialized, _ = await self._request(v1, 1, "initialize", {"protocolVersion": 1})
        self.assertEqual(initialized["protocolVersion"], 1)
        self.assertIn("agentCapabilities", initialized)
        v1.stdin.close()
        await v1.wait()
        self.assertEqual(v1.returncode, 0, await diagnostics)
