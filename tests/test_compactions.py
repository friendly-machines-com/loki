"""Manual compaction invariants; provider I/O is synthetic unless explicitly stated."""

import asyncio
import contextlib
import copy
import errno
import io
import json
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

from process_lifecycle_fixtures import observe_fixture
from loki_agent import acp_commands, acp_events, acp_worker, acps, authentications, compactions, connections, formats
from loki_agent import http_client, loki, model_requests, openai_models, protocols, recoveries
from loki_agent import replays, response_headers, savefiles, settings, sse, terminal_frontend, terminals, tool_runtime, usages
from loki_agent.sessions import Session


class CompactionFormatTests(unittest.TestCase):
    def checkpoint(self, protocol=formats.OPENAI_RESPONSES):
        item = {"type": "compaction", "encrypted_content": "opaque-sentinel", "extra": {"kept": [1, 2]}}
        return formats.model_response_event(protocol, [item], provider="native", endpoint="https://native.test/responses", model="model")

    def history(self):
        call = formats.tool_call_item("call-one", "Read", {"file_path": "synthetic"})
        return [formats.message_item("system", "saved instructions"),
                formats.message_item("user", "original user"),
                formats.model_response_event(formats.OPENAI_RESPONSES, [call]),
                formats.tool_result_for_call(call, "old tool body")]

    def test_zero_one_two_replacements_copy_containers_and_preserve_archive(self):
        archive = self.history()
        ordinary = formats.active_events(archive)
        self.assertEqual(ordinary, archive)
        self.assertIsNot(ordinary, archive)
        window = archive[:2] + [self.checkpoint()]
        record = formats.context_replace_event(window)
        window.append(formats.message_item("user", "not persisted"))
        archive.append(record)
        suffix = formats.message_item("user", "new suffix")
        archive.append(suffix)
        selected = formats.active_events(archive)
        self.assertEqual(selected, record["events"] + [suffix])
        selected.append(formats.message_item("user", "not installed"))
        self.assertEqual(len(record["events"]), 3)
        second = formats.context_replace_event([archive[0], suffix, self.checkpoint()])
        archive.append(second)
        self.assertEqual(formats.active_events(archive), second["events"])
        self.assertIn("old tool body", json.dumps(archive))
        self.assertEqual(formats.pending_tool_calls(archive), [])
        blob = formats.new_log_blob(archive, [])
        self.assertEqual(blob["schema"], "day-agent.session.v5")
        loaded, _todos = formats.load_log_blob(json.loads(json.dumps(blob)))
        self.assertEqual(formats.active_events(loaded), formats.active_events(archive))
        self.assertEqual(formats.new_log_blob(self.history(), [])["schema"], "day-agent.session.v4")
        with self.assertRaisesRegex(formats.TranscriptFormatError, "v5"):
            formats.load_log_blob({**blob, "schema": "day-agent.session.v4"})

    def test_invalid_or_unsettled_snapshots_are_rejected(self):
        call = formats.tool_call_item("pending", "Read", {})
        for window in [None, [None], [{"type": "context_replace", "events": []}],
                       [{"type": "message", "role": "root", "content": []}],
                       [formats.model_response_event(formats.OPENAI_RESPONSES, [{"type": "context_replace", "events": []}])],
                       [formats.model_response_event(formats.OPENAI_RESPONSES, [call])],
                       [formats.tool_result_item("missing", "orphan")]]:
            with self.subTest(window=window), self.assertRaises(formats.TranscriptFormatError):
                formats.context_replace_event(window)
        with self.assertRaisesRegex(formats.TranscriptFormatError, "unsupported"):
            formats.validate_events([{"type": "context_replace", "events": [], "policy": "rerun-me"}])

    def test_all_provider_projections_select_window_plus_suffix(self):
        old = [formats.message_item("user", "archived-only")]
        selected = [formats.message_item("user", "selected-only")]
        events = old + [formats.context_replace_event(selected), formats.message_item("user", "suffix")]
        for projected in [formats.items_to_openai_chat_messages(events),
                          formats.items_to_anthropic_parts(events),
                          formats.items_to_openai_responses_parts(events)]:
            text = json.dumps(projected)
            self.assertNotIn("archived-only", text)
            self.assertIn("selected-only", text)
            self.assertIn("suffix", text)

    def test_compaction_errors_keep_http_details_without_display_streaming_hint(self):
        error = model_requests.StreamingApiError(
            authentications.OPENAI_CHATGPT_RESPONSES_URL, 400, "Bad Request",
            '{"error":{"code":"context_length_exceeded","message":"Input too large"}}')
        text = compactions.failure_text(error)
        self.assertIn("HTTP 400", text)
        self.assertIn("Input too large", text)
        self.assertNotIn("LOKI_STREAM", text)
        self.assertIn("LOKI_STREAM=0", model_requests.format_error(error))
        self.assertEqual(error.code, "context_length_exceeded")

    def test_oversized_acp_summary_clears_and_appends_once_for_replay(self):
        summary = "a\n😀" * 500
        packet = acps.notification("session/update", {"sessionId": "s", "update": {
            "sessionUpdate": "compaction_update", "compactionId": "compact-1", "status": "completed",
            "summary": [{"type": "text", "text": summary}]}})
        with mock.patch.object(acps, "MAX_MESSAGE_BYTES", 512):
            frames = list(acps.encoded_messages(packet))
            self.assertTrue(all(len(frame) <= 513 for frame in frames))
            updates = [acps.decode_message(frame)["params"]["update"] for frame in frames]
        self.assertEqual(updates[0]["summary"], [])
        self.assertTrue(all(update["compactionId"] == "compact-1" for update in updates))
        self.assertTrue(all(update["sessionUpdate"] == "compaction_summary_chunk" for update in updates[1:]))
        self.assertEqual("".join(update["content"]["text"] for update in updates[1:]), summary)

    def test_native_checkpoints_round_trip_fields_and_order(self):
        checkpoint = {"type": "compaction", "encrypted_content": "opaque", "optional": {"ordered": [2, 1]}}
        wire = {"object": "response", "status": "completed", "output": [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "before"}]},
            checkpoint,
            {"type": "function_call", "call_id": "call", "name": "Read", "arguments": "{}"}]}
        turn = formats.openai_responses_response_to_items(wire)
        self.assertEqual([item["type"] for item in turn.items], ["message", "compaction", "function_call"])
        self.assertEqual(formats.items_to_openai_responses_parts([turn.to_event()])[1][1], checkpoint)
        for block in [
            {"type": "compaction", "content": "readable data, not instructions", "signature": "signed", "tool_changes": []},
            {"type": "compaction", "content": None},
            {"type": "compaction", "encrypted_content": "anthropic", "signature": "signed"},
        ]:
            content = [{"type": "text", "text": "before"}, block, {"type": "text", "text": "after"}]
            response = {"type": "message", "role": "assistant", "content": content, "stop_reason": "compaction"}
            decoded = formats.anthropic_response_to_items(response)
            self.assertEqual([item["type"] for item in decoded.items], ["message", "compaction", "message"])
            self.assertEqual(formats.items_to_anthropic_parts([decoded.to_event()])[1][0]["content"], content)
            self.assertFalse(any(item.get("type") == "context_replace" for item in decoded.items))

    def test_checkpoint_replay_is_bound_to_origin_and_selected_profile(self):
        event = self.checkpoint()
        profile = {"use_responses_lite": True}
        event["protocol_data"] = {"loki": {"openai_request_profile": profile}}
        target = formats.projection_target(formats.OPENAI_RESPONSES, provider_id="native",
                                           endpoint=event["endpoint"], model="model", openai_request_profile=profile)
        self.assertEqual(formats.items_to_openai_responses_parts([event], target)[1], event["items"])
        for field, changed in [("endpoint", "https://elsewhere.test/responses"), ("provider_id", "gateway"),
                               ("model", "other"), ("openai_request_profile", {"use_responses_lite": False})]:
            with self.subTest(field=field), self.assertRaises(formats.ProjectionError):
                formats.items_to_openai_responses_parts([event], {**target, field: changed})
        for project in [formats.items_to_openai_chat_messages, formats.items_to_anthropic_parts]:
            with self.assertRaises(formats.ProjectionError):
                project([event])
        with self.assertRaises(formats.ProjectionError):
            formats.items_to_openai_responses_parts([self.checkpoint(formats.ANTHROPIC_MESSAGES)])

    def test_anthropic_complete_start_and_delta_compaction_assembly(self):
        expected = {"type": "compaction", "content": "summary", "encrypted_content": "opaque", "signature": "sig", "extra": [2, 1]}
        for complete_start in [True, False]:
            with self.subTest(complete_start=complete_start):
                start = copy.deepcopy(expected) if complete_start else {"type": "compaction", "content": None, "signature": "sig", "extra": [2, 1]}
                events = [{"type": "message_start", "message": {"type": "message", "role": "assistant"}},
                          {"type": "content_block_start", "index": 0, "content_block": start}]
                if not complete_start:
                    events.extend([
                        {"type": "content_block_delta", "index": 0, "delta": {"type": "compaction_delta", "content": "sum", "encrypted_content": "op"}},
                        {"type": "content_block_delta", "index": 0, "delta": {"type": "compaction_delta", "content": "mary", "encrypted_content": "aque"}},
                    ])
                events.extend([{"type": "content_block_stop", "index": 0}, {"type": "message_stop"}])
                accumulator = protocols.AnthropicMessagesStreamAccumulator(lambda text: self.fail("checkpoint is not assistant text"))
                decoder = sse.SseDecoder()
                for data in events:
                    for event in decoder.feed(("data: " + json.dumps(data) + "\n\n").encode()):
                        accumulator.feed(event)
                self.assertEqual(accumulator.finish()["content"], [expected])

    def test_replacement_clears_usage_without_rendering_nested_checkpoint(self):
        archive = self.history()
        observation = formats.model_response_event(
            formats.OPENAI_RESPONSES, [], provider="native",
            endpoint="https://native.test/responses", model="model",
            usage={"input_tokens": 100, "output_tokens": 10})
        archive.append(observation)
        checkpoint = self.checkpoint()
        checkpoint["usage"] = {"input_tokens": 99999, "output_tokens": 99999}
        record = formats.context_replace_event(archive[:2] + [checkpoint])
        identity = (formats.OPENAI_RESPONSES, "native", "https://native.test/responses", "model")
        tracker = usages.ContextTracker()
        self.assertEqual(tracker.snapshot(archive, identity, None, live=True).usage.used, 110)
        archive.append(record)
        self.assertIsNone(tracker.snapshot(archive, identity, None, live=True).usage)
        self.assertIsNone(usages.ContextTracker().snapshot(copy.deepcopy(archive), identity, None).usage)
        self.assertIsNone(acp_events.context_usage("session", tracker.snapshot(archive, identity, None)))
        archive.append(observation)
        self.assertEqual(tracker.snapshot(archive, identity, None, live=True).usage.used, 110)
        rendered = str(savefiles.ResumeTranscriptRenderer().presentation(archive))
        classified = str([replays.classify_event(event) for event in archive])
        self.assertIn("[Context compacted]", rendered)
        self.assertNotIn("Context compacted", classified)
        for text in [rendered, classified]:
            self.assertEqual(text.count("original user"), 1)
            self.assertNotIn("opaque-sentinel", text)
            self.assertNotIn("99999", text)


class ManualCompactionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        with tempfile.NamedTemporaryFile(dir=directory) as log:
            log_path = log.name
        with tempfile.NamedTemporaryFile(dir=directory, delete=False, mode="w", encoding="utf-8") as observed:
            observation_path = observed.name
            json.dump({"version": 1, "endpoints": []}, observed)
        store = self.enterContext(contextlib.closing(response_headers.Store(observation_path)))
        self.broker = authentications.CredentialBroker()
        self.broker.install_openai_subscription(authentications.OpenAITokenSet(
            access_token="access-sentinel", refresh_token="refresh-sentinel", expires_at=10**12, last_refresh=10**12))
        profile = openai_models.CodexModelRequestProfile.from_catalog_model({
            "use_responses_lite": True, "supports_parallel_tool_calls": True,
            "supports_reasoning_summaries": True, "default_reasoning_level": "low", "default_reasoning_summary": "none"})
        config = connections.make_runtime_config(
            authentications.OPENAI_CHATGPT_RESPONSES_URL, formats.OPENAI_RESPONSES,
            model="compaction-test", provider_id="openai-subscription",
            credential_ref=authentications.CredentialRef.openai_subscription(), openai_request_profile=profile, stream=True,
            context_capacity=usages.ContextCapacity(1000, "configured"))
        # The native checkpoint journeys exercise an opted-in subscription.
        self.opt_in = settings.Settings(compaction=settings.CompactionSettings(allow_opaque_checkpoints=True))
        self.session = Session(shell_cwd=directory, response_headers=store, runtime_config=config,
                               credential_authority=self.broker, chat_log_path=log_path,
                               compaction_settings=self.opt_in.compaction)
        call = formats.tool_call_item("settled-call", "Read", {"file_path": "synthetic-only"})
        self.session.transcript_items = [
            formats.message_item("system", "saved system"),
            formats.message_item("user", "saved user"),
            formats.model_response_event(formats.OPENAI_RESPONSES, [call]),
            formats.tool_result_for_call(call, "uncommented-tool-fact")]
        self.session.session_todos = [{"content": "keep todo", "status": "pending", "priority": "high"}]
        self.session.file_observations["read-before-write-key"] = "keep observation"
        self.event = asyncio.Event()
        self.pipeline = tool_runtime.ToolHookPipeline()
        self.enterContext(mock.patch.object(loki, "_DEFAULT_SESSION", self.session))
        self.enterContext(mock.patch.object(loki, "TOOL_HOOK_PIPELINE", self.pipeline))
        # The test supplies the real sanctioned bootstrap as an opaque operand,
        # not unittest's dispatcher, a normalized ROOT, or python -m reentry.
        self.enterContext(mock.patch.object(
            loki, "_tool_bootstrap_command",
            return_value=[os.environ.get("LOKI_LAUNCHER", "./loki.py"), "--tool-exec"]))
        self.sent = []
        self.headers = []
        self.ordinary_outputs = []
        self.end_turns = []
        self.idle_routing = True
        self.mutate = None
        self.mode = "valid"
        self.before_archive = self.session.transcript_items
        self.before = copy.deepcopy(self.before_archive)
        self.enterContext(mock.patch.object(http_client, "async_http_stream", new=self.streaming))
        self.addAsyncCleanup(self.session.close_state)

    @contextlib.asynccontextmanager
    async def streaming(self, method, url, **kwargs):
        self.assertEqual(method, "POST")
        self.assertEqual(url, authentications.OPENAI_CHATGPT_RESPONSES_URL)
        self.assertEqual(kwargs["headers_in"]["Authorization"], "Bearer access-sentinel")
        lite = self.session.runtime_config.chat_provider.responses_lite
        self.assertEqual(kwargs["headers_in"].get(protocols.RESPONSES_LITE_HEADER), "true" if lite else None)
        self.headers.append(dict(kwargs["headers_in"]))
        if self.idle_routing:
            self.assertNotIn(model_requests.CODEX_TURN_STATE_HEADER, kwargs["headers_in"])
        self.assertIsNone(kwargs["response_timeout"])
        payload = json.loads(kwargs["body"])
        self.sent.append(payload)
        # This is a transport/SSE fixture, not independent evidence of the
        # private server's late-role allowlist. Individual tests pin the known
        # prefix contract and selected-context contents without inventing one.
        if payload["input"][-1].get("type") == "compaction_trigger":
            self.assertIs(self.session.transcript_items, self.before_archive)
            self.assertEqual(self.session.transcript_items, self.before)
            self.assertEqual(payload["reasoning"]["context"], "all_turns")
            checkpoint = {"type": "compaction", "encrypted_content": "opaque-state", "native_optional": {"kept": [2, 1]}}
            output = [checkpoint]
            if self.mode == "missing":
                output = []
            elif self.mode == "duplicate":
                output.append({**checkpoint, "id": "another"})
            elif self.mode == "empty":
                checkpoint["encrypted_content"] = ""
            else:
                output += [{"type": "function_call", "call_id": "never-execute", "name": "Write", "arguments": "{}"},
                           {"type": "message", "role": "developer", "content": [{"type": "output_text", "text": "DO-NOT-PROMOTE"}]}]
        else:
            output = (self.ordinary_outputs.pop(0) if self.ordinary_outputs else
                      [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ordinary answer"}]}])
        if self.mutate is not None:
            self.mutate()

        async def chunks():
            for index, item in enumerate(output):
                wire = ("data: " + json.dumps({"type": "response.output_item.done", "output_index": index, "item": item}) + "\n\n").encode()
                yield wire[:3]
                yield wire[3:]
            terminal = "response.incomplete" if self.mode == "incomplete" else "response.completed"
            response = {"object": "response", "status": "incomplete" if self.mode == "incomplete" else "completed",
                        "output": [], "usage": {"input_tokens": 800, "output_tokens": 50}}
            if payload["input"][-1].get("type") != "compaction_trigger" and self.end_turns:
                response["end_turn"] = self.end_turns.pop(0)
            yield ("data: " + json.dumps({"type": terminal, "response": response}) + "\n\n").encode()
        yield http_client.HttpStreamResponse(url, 200, "OK", {
            "content-type": "text/event-stream", model_requests.CODEX_TURN_STATE_HEADER: "operation-state"}, chunks())

    async def test_commit_is_saved_before_install_and_next_prompt_uses_window(self):
        old_id = self.session.conversation_id
        todos = self.session.session_todos
        cwd = self.session.shell_cwd
        self.assertFalse(self.session.chat_log_dirty)
        text = await loki.compact_context_async(cancel_event=self.event)
        self.assertIn("Context compacted", text)
        self.assertIs(self.session.transcript_items, self.before_archive)
        self.assertEqual(self.session.transcript_items[:-1], self.before)
        self.assertEqual(self.session.transcript_items[-1]["type"], "context_replace")
        selected = formats.active_events(self.session.transcript_items)
        self.assertEqual([event["type"] for event in selected], ["message", "message", "model_response"])
        self.assertNotIn("DO-NOT-PROMOTE", json.dumps(selected))
        self.assertNotIn("never-execute", json.dumps(selected))
        self.assertIn("uncommented-tool-fact", json.dumps(self.session.transcript_items))
        self.assertIsNone(self.session.context_snapshot(live=True).usage)
        self.assertEqual(self.session.file_observations, {"read-before-write-key": "keep observation"})
        self.assertIs(self.session.session_todos, todos)
        self.assertEqual(self.session.shell_cwd, cwd)
        self.assertEqual(self.session.conversation_id, old_id)
        with open(self.session.chat_log_path, encoding="utf-8") as stream:
            loaded, loaded_todos, _state, _toolsets = savefiles.read_chat_log(stream)
        self.assertEqual(loaded_todos, todos)
        self.assertEqual(formats.active_events(loaded), selected)
        self.session.transcript_items.append(formats.message_item("user", "next ordinary prompt"))
        turn = await model_requests.async_chat_completion(
            self.session.transcript_items, None, context=loki._model_request_context(),
            thinking=loki.capture_turn_settings())
        self.assertEqual(formats.item_text(turn.to_event()), "ordinary answer")
        self.assertEqual(len(self.sent), 2)
        self.assertNotIn("uncommented-tool-fact", json.dumps(self.sent[-1]))
        self.assertIn("opaque-state", json.dumps(self.sent[-1]))
        self.assertIn("additional_tools", [item.get("type") for item in self.sent[0]["input"]])
        self.assertEqual(self.sent[0]["input"][-1], {"type": "compaction_trigger"})

    def select_chat(self, kind=formats.OPENAI_CHAT, *, stream=False):
        self.session.runtime_config = connections.make_runtime_config(
            "https://example.test/v1", kind, model="chat-model", stream=stream)
        self.session.transcript_items = [
            formats.instruction_item("original instructions"), formats.message_item("user", "first task"),
            formats.model_response_event(kind, [formats.message_item("assistant", "long work " * 100)]),
            formats.instruction_item("mode updated", authority="developer"),
            formats.message_item("user", "current task")]

    @staticmethod
    def chat_reply(text):
        return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}

    async def test_text_summary_uses_helper_but_measures_the_continuing_main_projection(self):
        self.select_chat(formats.OPENAI_CHAT)
        main = self.session.runtime_config
        helper = connections.make_runtime_config('https://summary.test/v1', formats.ANTHROPIC_MESSAGES, model='brief')
        configuration = settings.Settings(named_connections={'short': connections.connection_descriptor_from_config(helper)})
        configuration.selections['compaction'] = settings.SelectionPolicy(['short'])
        self.session.routes = loki.selections.Routes(configuration)
        turn = formats.DecodedTurn([formats.message_item('assistant', '<summary>short</summary>')])
        with mock.patch.object(model_requests, 'async_chat_completion', return_value=turn) as sample, \
                mock.patch.object(model_requests, 'sampling_payload', wraps=model_requests.sampling_payload) as project:
            summary = await loki.compact_context_async(cancel_event=self.event, tools=[])
        self.assertEqual(summary.text, 'short')
        self.assertEqual(sample.await_args.kwargs['context'].config.model, 'brief')
        self.assertEqual([call.kwargs['context'].config for call in project.call_args_list], [main, main])
        self.assertIs(self.session.runtime_config, main)

    async def test_switching_text_summary_rechecks_gate_without_switching_main(self):
        self.select_chat(formats.OPENAI_CHAT)
        main = self.session.runtime_config
        helper = connections.make_runtime_config('https://summary.test/v1', formats.OPENAI_CHAT, model='brief')
        configuration = settings.Settings(named_connections={'short': connections.connection_descriptor_from_config(helper)})
        configuration.selections['compaction'] = settings.SelectionPolicy(['short'], fallback='main')
        self.session.routes = loki.selections.Routes(configuration)
        policy = mock.AsyncMock(return_value=recoveries.RetryDecision.from_output({'action': 'fallback'}))
        self.configure_hooks(f'[hook.post_compact.audit]\ncwd = {self.session.shell_cwd}\ncommand.0 = audit\non_error = deny\n')
        audit = self.enterContext(mock.patch.object(tool_runtime, '_run_hook_command', return_value={}))
        events = []
        answers = [http_client.HttpResponse(helper.chat_provider.chat_url, 503, 'Busy', {}, b'{}'),
                   http_client.HttpResponse(main.chat_provider.chat_url, 200, 'OK', {},
                                            json.dumps(self.chat_reply('<summary>short</summary>')).encode())]
        with mock.patch.object(http_client, 'async_http_request', side_effect=answers) as post, \
                mock.patch.object(self.pipeline, 'prepare_compaction', new=mock.AsyncMock()) as gate:
            summary = await loki.compact_context_async(cancel_event=self.event, tools=[], on_switch=events.append,
                                                       recovery=recoveries.TurnRecovery(policy, self.event))
        self.assertEqual(summary.text, 'short')
        self.assertEqual([call.args[1] for call in post.await_args_list], [helper.chat_provider.chat_url, main.chat_provider.chat_url])
        self.assertEqual([call.args[0]['model'] for call in gate.await_args_list], ['brief', main.model])
        audit.assert_awaited_once()
        self.assertEqual(audit.await_args.args[1]['model'], main.model)
        self.assertEqual(audit.await_args.args[1]['summary']['text'], 'short')
        self.assertEqual(events[0]['type'], 'model_switch')
        self.assertIs(self.session.runtime_config, main)
        policy.assert_awaited_once()
        self.assertEqual(policy.await_args.args[0]['purpose'], 'compaction')

    async def test_text_selection_storage_recompaction_and_model_switch(self):
        raw = " \n<summary>keep this fact</summary>\n"
        for kind, body in [
                (formats.OPENAI_CHAT, self.chat_reply(raw)),
                (formats.ANTHROPIC_MESSAGES, {"type": "message", "role": "assistant", "stop_reason": "end_turn",
                                              "content": [{"type": "text", "text": raw}]}),
                (formats.OPENAI_RESPONSES, {"object": "response", "status": "completed", "output": [
                    {"type": "reasoning", "encrypted_content": "do not retain"},
                    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": raw}]}]})]:
            with self.subTest(kind=kind):
                self.select_chat(kind)
                original = copy.deepcopy(self.session.transcript_items)
                provider = self.session.runtime_config.chat_provider
                tools = loki.offered_tools({"Read", "Write"})
                ordinary = provider.chat_payload(original, tools, self.session.model)
                response = http_client.HttpResponse(provider.chat_url, 200, "OK", {}, json.dumps(body).encode())
                with mock.patch.object(http_client, "async_http_request", return_value=response) as post, \
                        mock.patch.object(self.pipeline, "prepare_compaction", new=mock.AsyncMock()) as gate:
                    summary = await loki.compact_context_async(cancel_event=self.event, tools=tools)
                    self.assertEqual(await loki.compact_context_async(cancel_event=self.event), "Nothing to compact.")
                    gate.assert_awaited_once()
                    self.assertEqual(gate.await_args.args[0]["operation"], "client_summary")
                    post.assert_awaited_once()
                    self.assertEqual(post.await_args.args[1], provider.chat_url)
                    request = json.loads(post.await_args.kwargs["body"])
                    # Removing the summary request must recover the ordinary
                    # payload, including the tools that were never used.
                    last = request["input" if kind == formats.OPENAI_RESPONSES else "messages"].pop()
                    self.assertEqual(last["role"], "user")
                    text = last["content"] if kind == formats.OPENAI_CHAT else formats.item_text(last)
                    self.assertEqual(text, compactions.SUMMARY_PROMPT)
                    self.assertEqual(summary.prompt, text)
                    self.assertEqual(request, ordinary)
                self.assertEqual(summary.text, "keep this fact")
                saved = savefiles.read_chat_log_snapshot(self.session.chat_log_path).events
                self.assertEqual(saved[:-1], original)
                self.assertEqual(formats.user_prompt_history(saved), ["first task", "current task"])
                active = formats.active_events(saved)
                self.assertEqual(active[:2], [original[0], original[3]])
                self.assertEqual(active[-1], original[-1])
                self.assertEqual(formats.item_text(active[2]), raw)
                self.assertEqual(active[2]["role"], "assistant")
                self.assertEqual(formats.CompactionSummary.from_window(active), summary)
                self.assertNotIn("do not retain", json.dumps(active))
                self.assertFalse(formats.has_active_checkpoint(saved))
                self.assertIsNone(self.session.context_snapshot(live=True).usage)
                other = connections.make_runtime_config("https://different.test/v1", formats.OPENAI_CHAT, model="other")
                loki.apply_runtime_config(other)
                projected = json.dumps(other.chat_provider.chat_payload(saved, None, "other"))
                self.assertNotIn(json.dumps(compactions.SUMMARY_PROMPT), projected)
                self.assertNotIn("long work", projected)
                self.assertIn("keep this fact", projected)
                self.session.transcript_items.append(formats.message_item("user", "another task"))
                turn = formats.DecodedTurn([formats.message_item("assistant", "<summary>new</summary>")])
                with mock.patch.object(model_requests, "async_chat_completion", return_value=turn) as sample:
                    await loki.compact_context_async(cancel_event=self.event)
                self.assertNotIn("long work", json.dumps(sample.await_args.args[0]))
                self.assertNotIn("keep this fact", json.dumps(formats.active_events(self.session.transcript_items)))
                self.assertEqual(formats.user_prompt_history(self.session.transcript_items), ["first task", "current task", "another task"])

    async def test_text_compaction_shrinks_one_long_turn_without_splitting_tools_or_consuming_retries(self):
        self.select_chat()
        active = self.session.transcript_items = [formats.instruction_item("saved"), formats.message_item("user", "work")]
        for number in range(4):
            calls = [formats.tool_call_item(f"{number}-{n}", "Read", {}) for n in range(2)]
            active.append(formats.model_response_event(formats.OPENAI_CHAT, calls))
            active.extend(formats.tool_result_for_call(call, "fact-" + call["call_id"] + " " * 500) for call in calls)
        before = copy.deepcopy(active)
        requests = []
        keys = []

        async def submit(method, url, **kwargs):
            requests.append(json.loads(kwargs["body"]))
            keys.append(kwargs["headers_in"]["Idempotency-Key"])
            status, body = [
                (413, {}), (400, {"error": {"code": "context_length_exceeded"}}),
                (503, {"error": {"message": "try again"}}), (200, self.chat_reply("<summary>first results</summary>"))][len(requests) - 1]
            return http_client.HttpResponse(url, status, "fixture", {}, json.dumps(body).encode())

        policy = mock.AsyncMock(return_value=recoveries.RetryDecision(0))
        with mock.patch.object(http_client, "async_http_request", new=submit), \
                mock.patch.object(self.pipeline, "prepare_compaction", new=mock.AsyncMock()) as gate, contextlib.redirect_stderr(io.StringIO()):
            summary = await loki.compact_context_async(cancel_event=self.event, recovery=recoveries.TurnRecovery(policy, self.event))
        gate.assert_awaited_once()
        policy.assert_awaited_once()
        self.assertEqual(policy.await_args.args[0]["http_status"], 503)
        self.assertEqual(len(set(keys)), 3)
        self.assertEqual(keys[2], keys[3])
        self.assertEqual([sum(m["role"] == "tool" for m in r["messages"]) for r in requests], [8, 6, 2, 2])
        self.assertEqual(summary.submitted, 5)
        selected = formats.active_events(active)
        self.assertEqual(selected[2:], before[1:2] + before[5:])
        self.assertEqual(active[:-1], before)
        self.assertEqual(formats.pending_tool_calls(active), [])

    async def test_streamed_size_rejection_does_not_replay_the_same_request(self):
        self.select_chat(stream=True)
        bodies = []
        policy = mock.AsyncMock(return_value=recoveries.RetryDecision(None))

        @contextlib.asynccontextmanager
        async def stream(method, url, **kwargs):
            bodies.append(json.loads(kwargs["body"]))

            async def chunks():
                if len(bodies) == 1:
                    yield b'data: {"error":{"code":"context_length_exceeded","message":"too long"}}\n\n'
                else:
                    yield b'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":"<summary>ok</summary>"},"finish_reason":"stop"}]}\n\n'
                    yield b'data: [DONE]\n\n'
            yield http_client.HttpStreamResponse(url, 200, "OK", {"content-type": "text/event-stream"}, chunks())

        with mock.patch.object(http_client, "async_http_stream", new=stream):
            summary = await loki.compact_context_async(cancel_event=self.event, recovery=recoveries.TurnRecovery(policy, self.event))
        self.assertEqual(summary.text, "ok")
        self.assertEqual(len(bodies), 2)
        self.assertLess(len(bodies[1]["messages"]), len(bodies[0]["messages"]))
        policy.assert_not_awaited()

    async def test_messages_pause_is_resumed_before_servicing_summary(self):
        self.select_chat(formats.ANTHROPIC_MESSAGES)
        requests = compactions.Requests()
        sequence = []

        async def sample(events, **kwargs):
            sequence.append("sample")
            if len(sequence) == 1:
                requests.request()
                return formats.DecodedTurn([formats.message_item("assistant", "paused")], {
                    "protocol": formats.ANTHROPIC_MESSAGES, "stop_reason": "pause_turn"})
            self.assertEqual(events[-1]["stop_reason"], "pause_turn")
            return formats.DecodedTurn([formats.message_item("assistant", "done")], {
                "protocol": formats.ANTHROPIC_MESSAGES, "stop_reason": "end_turn"})

        async def summarize(events, *args, **kwargs):
            sequence.append("summary")
            self.assertEqual(events[-2]["stop_reason"], "end_turn")
            return formats.DecodedTurn([formats.message_item("assistant", "<summary>finished</summary>")])

        with mock.patch.object(model_requests, "async_chat_completion", side_effect=summarize):
            answer = await loki.run_tool_loop_async(self.session.transcript_items, chat_fn=sample,
                                                    cancel_event=self.event, compaction_requests=requests)
        self.assertEqual(sequence, ["sample", "sample", "summary"])
        self.assertEqual(answer, "done")
        self.assertEqual(self.session.transcript_items[-1]["type"], "context_replace")

    async def test_unusable_summaries_do_not_publish_or_execute(self):
        self.select_chat()
        original = copy.deepcopy(self.session.transcript_items)
        valid = "<summary>text</summary>"
        answer = formats.message_item("assistant", valid)
        turns = [formats.DecodedTurn([formats.message_item("assistant", value)]) for value in [
            "plain", "<summary> </summary>", valid + valid, "before" + valid, valid + "after", "<summary>unclosed",
            "<analysis>notes</analysis>\n" + valid, "<summary>" + "huge" * 500 + "</summary>"]]
        turns.extend([formats.DecodedTurn([answer, formats.tool_call_item("never", "Write", {})]),
                      formats.DecodedTurn([formats.message_item("system", valid)]),
                      formats.DecodedTurn([answer], {"end_turn": False}),
                      formats.DecodedTurn([answer], {"stop_reason": "content_filter"}),
                      formats.DecodedTurn([answer], {"stop_reason": "pause_turn"}),
                      formats.DecodedTurn([answer], {"stop_reason": "length"}, complete=False)])
        for turn in turns:
            with self.subTest(response=turn.metadata), mock.patch.object(model_requests, "async_chat_completion", return_value=turn) as sample, \
                    mock.patch.object(loki, "execute_tool_call_async") as execute:
                with self.assertRaises((formats.TranscriptFormatError, compactions.CompactionError)):
                    await loki.compact_context_async(cancel_event=self.event)
                sample.assert_awaited_once()
                execute.assert_not_awaited()
                self.assertEqual(self.session.transcript_items, original)
                self.assertEqual(savefiles.read_chat_log_snapshot(self.session.chat_log_path).events, original)

    async def test_text_size_failure_stops_on_cancel_staleness_or_no_smaller_prefix(self):
        for mode in ["cancel", "stale", "indivisible", "unknown"]:
            self.select_chat()
            self.event.clear()
            if mode == "indivisible":
                self.session.transcript_items = self.session.transcript_items[:3]
            original = copy.deepcopy(self.session.transcript_items)

            async def fail(*args, **kwargs):
                if mode == "cancel":
                    self.event.set()
                if mode == "stale":
                    self.session.runtime_config.model = "changed"
                raise model_requests.ApiError("fixture", 400, "bad", "{}" if mode == "unknown" else '{"error":{"code":"context_length_exceeded"}}')

            expected = {"cancel": recoveries.Cancelled, "stale": compactions.CompactionError,
                        "indivisible": compactions.CompactionError, "unknown": model_requests.ApiError}
            with self.subTest(mode=mode), mock.patch.object(model_requests, "async_chat_completion", side_effect=fail) as sample:
                with self.assertRaises(expected[mode]):
                    await loki.compact_context_async(cancel_event=self.event)
                sample.assert_awaited_once()
                self.assertEqual(self.session.transcript_items, original)
                self.assertEqual(savefiles.read_chat_log_snapshot(self.session.chat_log_path).events, original)

    async def test_acp_load_replays_committed_compactions_in_place_without_checkpoint_content(self):
        messages = []
        worker = acp_worker.Worker(self.session, messages.append)
        worker.can_report_compaction = True
        for identifier in [1, 2]:
            self.before = copy.deepcopy(self.session.transcript_items)
            await worker.handle(acps.request(identifier, "session/prompt", self.params("/compact")))
        live = [packet["params"]["update"] for packet in messages if "params" in packet]
        completed = [update for update in live if update.get("status") == "completed"]
        self.assertEqual(len({update["compactionId"] for update in completed}), 2)
        self.assertNotIn("usage_update", [update["sessionUpdate"] for update in live])
        self.assertNotIn(completed[0]["compactionId"], json.dumps(self.sent[1]))
        self.session.transcript_items = savefiles.read_chat_log_snapshot(self.session.chat_log_path).events
        for version, capable in [(1, False), (1, True), (2, True)]:
            replay = []
            reader = acp_worker.Worker(self.session, replay.append)
            reader.protocol_version = version
            reader.can_report_compaction = capable
            reader._replay_transcript()
            updates = [packet["params"]["update"] for packet in replay]
            self.assertEqual([update for update in updates if update["sessionUpdate"] == "compaction_update"],
                             completed if capable else [])
            self.assertNotIn("[Context compacted]", json.dumps(updates))
            self.assertEqual(json.dumps(updates).count("saved user"), 1)
            self.assertNotIn("opaque-state", json.dumps(updates))
            self.assertNotIn("usage_update", [update["sessionUpdate"] for update in updates])

    async def test_startup_noop_preserves_first_mode_prefix_without_any_publication(self):
        self.session.transcript_items = [formats.message_item("system", "saved initial instructions")]
        self.before_archive = self.session.transcript_items
        self.before = copy.deepcopy(self.before_archive)
        with mock.patch.object(loki, "save_chat_log") as save, \
                mock.patch.object(self.pipeline, "prepare_compaction", new=mock.AsyncMock()) as policy:
            self.assertEqual(await loki.compact_context_async(cancel_event=self.event), "Nothing to compact.")
            save.assert_not_called()
            policy.assert_not_called()
        self.assertEqual(self.sent, [])
        self.assertIsNone(self.session.last_instructed_agent_mode)
        self.assertEqual(self.session.transcript_items, self.before)
        loki.record_agent_mode_instruction()
        self.session.transcript_items.append(formats.message_item("user", "first normal prompt"))
        before_request = copy.deepcopy(self.session.transcript_items)
        turn = await model_requests.async_chat_completion(
            self.session.transcript_items, None, context=loki._model_request_context(), thinking=loki.capture_turn_settings())
        self.assertEqual(formats.item_text(turn.to_event()), "ordinary answer")
        self.assertEqual([item.get("type") for item in self.sent[-1]["input"]], ["message", "message"])
        self.assertEqual([item.get("role") for item in self.sent[-1]["input"]], ["developer", "user"])
        self.assertIn("Normal mode is active", self.sent[-1]["input"][0]["content"][0]["text"])
        self.assertEqual(self.session.transcript_items, before_request)
        count = len(self.session.transcript_items)
        loki.record_agent_mode_instruction()
        self.assertEqual(len(self.session.transcript_items), count)
        loaded, _todos = formats.load_log_blob(formats.new_log_blob(self.session.transcript_items, []))
        replayed = self.session.runtime_config.chat_provider.streaming_chat_payload(loaded, None, self.session.model)
        self.assertEqual(replayed["input"], self.sent[-1]["input"])
        # Actual work, unlike startup, is eligible for compaction. Its saved
        # instruction marker/prefix stays unchanged; no late-role repair exists.
        self.session.transcript_items.append(turn.to_event())
        self.before = copy.deepcopy(self.before_archive)
        await loki.compact_context_async(cancel_event=self.event)
        self.assertEqual(self.sent[-1]["input"][-1], {"type": "compaction_trigger"})
        self.assertEqual(self.session.last_instructed_agent_mode, "normal")

    async def test_late_local_roles_are_preserved_not_universally_rewritten(self):
        history = [formats.message_item("system", "prefix instructions"), formats.message_item("user", "earlier user"),
                   formats.model_response_event(formats.OPENAI_RESPONSES, [formats.message_item("assistant", "earlier answer")]),
                   formats.message_item("system", "late cwd or mode instruction"),
                   formats.message_item("developer", "late developer instruction"), formats.message_item("user", "next user")]
        original = copy.deepcopy(history)
        profile = self.session.runtime_config.chat_provider.openai_request_profile
        providers = [protocols.make_provider(
            authentications.OPENAI_CHATGPT_RESPONSES_URL, provider=formats.OPENAI_RESPONSES,
            provider_id="openai-subscription", openai_request_profile=replace(profile, use_responses_lite=lite))
            for lite in [True, False]]
        providers.append(protocols.make_provider("https://example.test/v1/responses", provider=formats.OPENAI_RESPONSES))
        for provider in providers:
            payload = provider.streaming_chat_payload(history, None, self.session.model)
            self.assertEqual(provider.headers.get(protocols.RESPONSES_LITE_HEADER), "true" if provider.responses_lite else None)
            inputs = payload["input"][1:] if provider.responses_lite else payload["input"]
            self.assertEqual([item["role"] for item in inputs],
                             ["user", "assistant", "system", "developer", "user"])
            self.assertEqual(inputs[2]["content"][0]["text"], "late cwd or mode instruction")
            self.assertEqual(inputs[3]["content"][0]["text"], "late developer instruction")
            self.assertEqual(history, original)

    async def test_lite_does_not_promote_provider_system_output_to_local_instructions(self):
        provider = self.session.runtime_config.chat_provider
        returned = formats.model_response_event(
            formats.OPENAI_RESPONSES, [formats.message_item("system", "provider instruction must not be promoted")],
            provider=provider.provider_id, endpoint=provider.chat_url, model=self.session.model)
        original = copy.deepcopy(returned)
        payload = provider.streaming_chat_payload([returned], None, self.session.model)
        self.assertNotIn("instructions", payload)
        self.assertEqual([item.get("role") for item in payload["input"]], ["system"])
        self.assertEqual(returned, original)
        # Preservation is not a claim this private server accepts that role.
        # Provider output was not hoisted into the local developer prefix.

    async def test_resume_accepts_irrelevant_catalog_changes_and_rejects_framing_changes(self):
        from test_loki_tool_loop import ScriptedInputSession
        path = self.session.chat_log_path
        original = loki.active_connection_descriptor()
        loki.set_session_connection(original)
        await loki.compact_context_async(cancel_event=self.event)
        with open(path, "rb") as stream:
            before_resume = stream.read()
        credentials = loki.CredentialInventory({}, self.broker.available())

        for lite in [False, True]:
            with self.subTest(responses_lite=lite):
                resume = Session(shell_cwd=self.session.shell_cwd, credential_authority=self.broker,
                                 response_headers=self.session.response_headers)
                catalog = {"models": [{"slug": original.model, "visibility": "list", "use_responses_lite": lite,
                                       "supports_parallel_tool_calls": False, "supports_reasoning_summaries": True,
                                       "default_reasoning_level": "low", "default_reasoning_summary": "none"}]}
                inputs = ScriptedInputSession(["next prompt", "/quit"] if lite else ["/quit"])
                sent_before = len(self.sent)
                with mock.patch.object(loki, "_DEFAULT_SESSION", resume), \
                        mock.patch.object(loki, "CREDENTIALS", credentials), \
                        mock.patch.object(loki.modelsdev, "fetch_openai_subscription_models", new=mock.AsyncMock(return_value=catalog)), \
                        mock.patch.object(terminal_frontend, "confirm_saved_connection_async", new=mock.AsyncMock(return_value=True)) as confirm, \
                        mock.patch.object(terminal_frontend, "input_session", return_value=inputs), \
                        mock.patch.object(terminal_frontend.terminals, "open_terminal_stdin"), \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as errors:
                    # Observe the resumed request without automatically compacting
                    # the fixture's next 85% response.
                    config = settings.Settings(compaction=settings.CompactionSettings(auto_threshold_percent=0))
                    self.assertEqual(await terminal_frontend.async_main(["-r", path], config), 0)
                if lite:
                    confirm.assert_awaited_once()
                    self.assertEqual(len(self.sent), sent_before + 1)
                    self.assertEqual(sum(item.get("type") == "compaction" for item in self.sent[-1]["input"]), 1)
                    self.assertNotIn("uncommented-tool-fact", json.dumps(self.sent[-1]))
                else:
                    confirm.assert_not_awaited()
                    self.assertEqual(len(self.sent), sent_before)
                    self.assertIn("cannot replay this compaction checkpoint", errors.getvalue())
                    with open(path, "rb") as stream:
                        self.assertEqual(stream.read(), before_resume)

    async def test_acp_model_switch_rejects_incompatible_checkpoint_before_change(self):
        path = self.session.chat_log_path
        original = loki.active_connection_descriptor()
        loki.set_session_connection(original)
        await loki.compact_context_async(cancel_event=self.event)
        worker = acp_worker.Worker(self.session, lambda message: None)
        self.addAsyncCleanup(worker.close)
        new_profile = replace(original.openai_request_profile, use_responses_lite=False)
        incompatible = replace(original, openai_request_profile=new_profile)
        worker._set_choices([
            worker._saved_choice(original),
            [{"value": "alternate", "name": "Alternate framing"}, incompatible],
        ], "loki-saved")
        credentials = loki.CredentialInventory({}, self.broker.available())
        with mock.patch.object(loki, "CREDENTIALS", credentials):
            for method in ["session/describe_config_selection", "session/set_config_option"]:
                with self.subTest(method=method), self.assertRaisesRegex(acps.TransportError, "cannot replay this compaction checkpoint"):
                    await worker.dispatch(method, {"configId": "model", "value": "alternate"})
        self.assertEqual(worker.config_options()[0]["currentValue"], "loki-saved")
        self.assertEqual(loki.active_connection_descriptor(), original)
        with open(path, encoding="utf-8") as stream:
            _, _, state, _ = savefiles.read_chat_log(stream)
        self.assertEqual(state["connection"], original.to_dict())

    @staticmethod
    def recap():
        return [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "<summary>done</summary>"}]}]

    async def test_subscription_defaults_to_text_on_both_profiles_even_with_display_streaming_off(self):
        self.session.compaction_settings = settings.Settings().compaction
        profile = self.session.runtime_config.chat_provider.openai_request_profile
        for lite in [False, True]:
            with self.subTest(lite=lite):
                self.session.transcript_items = copy.deepcopy(self.before)
                self.session.runtime_config = connections.make_runtime_config(
                    authentications.OPENAI_CHATGPT_RESPONSES_URL, formats.OPENAI_RESPONSES,
                    model="compaction-test", provider_id="openai-subscription", stream=False,
                    credential_ref=authentications.CredentialRef.openai_subscription(),
                    openai_request_profile=replace(profile, use_responses_lite=lite))
                self.ordinary_outputs = [self.recap()]
                with mock.patch.object(self.pipeline, "prepare_compaction", new=mock.AsyncMock()) as gate, \
                        mock.patch.object(http_client, "async_http_request", side_effect=AssertionError("expected SSE")):
                    result = await loki.compact_context_async(cancel_event=self.event)
                self.assertEqual(gate.await_args.args[0]["operation"], "client_summary")
                self.assertEqual(result.text, "done")
                self.assertTrue(self.sent[-1]["stream"])
                self.assertEqual(formats.item_text(self.sent[-1]["input"][-1]), compactions.SUMMARY_PROMPT)
                self.assertNotIn("compaction_trigger", json.dumps(self.sent[-1]))
                self.assertFalse(self.session.runtime_config.stream)
                saved = savefiles.read_chat_log_snapshot(self.session.chat_log_path)
                self.assertFalse(formats.has_active_checkpoint(saved.events))
                self.assertNotIn("allow_opaque_checkpoints", json.dumps(saved.state))

    async def test_subscription_text_waits_for_continuation_in_the_same_acp_turn(self):
        self.session.compaction_settings = settings.Settings().compaction
        self.idle_routing = False
        self.end_turns = [False, True]
        self.ordinary_outputs = [self.recap(), self.recap(), self.recap()]
        messages = []
        worker = acp_worker.Worker(self.session, messages.append)
        worker.protocol_version = 2
        self.addAsyncCleanup(worker.close)

        def request():
            if len(self.sent) == 1:
                worker.compaction_requests.request()

        self.mutate = request
        await worker.handle(acps.request(1, "session/prompt", self.params("continue work")))
        await worker._prompt_task
        self.assertEqual(len(self.sent), 3)
        self.assertNotIn(compactions.SUMMARY_PROMPT, [formats.item_text(item) for item in self.sent[1]["input"]])
        self.assertEqual(formats.item_text(self.sent[2]["input"][-1]), compactions.SUMMARY_PROMPT)
        updates = [packet["params"]["update"] for packet in messages if "params" in packet]
        self.assertEqual([update["state"] for update in updates if "state" in update], ["running", "idle"])
        self.assertEqual(updates[-1]["stopReason"], "end_turn")
        self.assertEqual([update["summary"] for update in updates if "summary" in update], [[{"type": "text", "text": "done"}]])

    async def test_text_overflow_cannot_leave_an_old_checkpoint_in_the_unsent_suffix(self):
        self.before_archive.insert(1, formats.message_item("user", "old question " * 100))
        self.before = copy.deepcopy(self.before_archive)
        await loki.compact_context_async(cancel_event=self.event)
        path = self.session.chat_log_path
        self.session.compaction_settings = settings.Settings().compaction
        loki.load_chat_log(path)
        saved = copy.deepcopy(self.session.transcript_items)
        self.assertTrue(formats.has_active_checkpoint(saved))
        oversized = model_requests.ApiError("fixture", 413, "too large", "")
        with mock.patch.object(model_requests, "async_chat_completion", side_effect=oversized) as attempt:
            with self.assertRaises(compactions.CompactionError):
                await loki.compact_context_async(cancel_event=self.event)
        attempt.assert_awaited_once()
        self.assertEqual(savefiles.read_chat_log_snapshot(path).events, saved)

        self.session.transcript_items.append(formats.message_item("user", "new work"))
        reply = formats.DecodedTurn([formats.message_item("assistant", "<summary>converted</summary>")])
        with mock.patch.object(model_requests, "async_chat_completion", side_effect=[oversized, reply]) as attempts:
            await loki.compact_context_async(cancel_event=self.event)
        self.assertTrue(formats.has_active_checkpoint(attempts.await_args.args[0]))
        self.assertNotIn("new work", json.dumps(attempts.await_args.args[0]))
        result = savefiles.read_chat_log_snapshot(path).events
        self.assertEqual(result[:len(saved)], saved)
        self.assertFalse(formats.has_active_checkpoint(result))
        self.assertEqual(formats.item_text(formats.active_events(result)[-1]), "new work")

    async def test_inline_opaque_response_rejected_before_save_recovery_or_tool_execution(self):
        self.session.compaction_settings = settings.Settings().compaction
        self.idle_routing = False
        for kind in ["compaction", "compaction_summary", "context_compaction"]:
            self.ordinary_outputs = [[{"type": kind, "encrypted_content": "opaque", "content": "preview"},
                                      {"type": "function_call", "name": "Write", "call_id": "never", "arguments": "{}"}]]
            policy = mock.AsyncMock(return_value=recoveries.RetryDecision(None))
            events = []
            with self.subTest(kind=kind), mock.patch.object(loki, "execute_tool_call_async") as execute:
                await loki.run_tool_loop_async(self.session.transcript_items, cancel_event=self.event, on_event=events.append,
                                               recovery=recoveries.TurnRecovery(policy, self.event))
                execute.assert_not_awaited()
                policy.assert_not_awaited()
                self.assertEqual(self.session.transcript_items, self.before)
                self.assertEqual(events[-1]["type"], "transcript_error")
                self.assertIn("opaque compaction checkpoint", str(events[-1]["error"]))

    async def test_messages_readable_compaction_and_reasoning_are_not_opaque_checkpoints(self):
        self.session.compaction_settings = settings.Settings().compaction
        self.select_chat(formats.ANTHROPIC_MESSAGES)
        content = [{"type": "redacted_thinking", "data": "private-reasoning"},
                   {"type": "compaction", "content": "Readable retained history", "signature": "proof", "tool_changes": []}]
        response = formats.anthropic_response_to_items({"type": "message", "role": "assistant", "content": content,
                                                        "stop_reason": "compaction"})
        archive = self.session.transcript_items
        await loki.run_tool_loop_async(archive, chat_fn=mock.AsyncMock(return_value=response))
        self.assertEqual(formats.items_to_anthropic_parts([archive[-1]])[1][0]["content"], content)
        for extra in [{"encrypted_content": "ciphertext"}, {"unknown_state": "provider-only"}, {"content": None}]:
            with self.subTest(extra=extra):
                blocked = formats.anthropic_response_to_items({"type": "message", "role": "assistant",
                                                              "content": [{**content[1], **extra}], "stop_reason": "compaction"})
                events = []
                before = copy.deepcopy(archive)
                await loki.run_tool_loop_async(archive, chat_fn=mock.AsyncMock(return_value=blocked), on_event=events.append)
                self.assertEqual(events[-1]["type"], "transcript_error")
                self.assertEqual(archive, before)

    async def test_display_stream_setting_does_not_disable_compaction_stream(self):
        self.session.runtime_config.stream = False
        await loki.compact_context_async(cancel_event=self.event)
        self.assertTrue(self.sent[0]["stream"])

    async def test_repeated_compaction_submits_current_window_not_archive(self):
        await loki.compact_context_async(cancel_event=self.event)
        self.before_archive = self.session.transcript_items
        self.before = copy.deepcopy(self.before_archive)
        await loki.compact_context_async(cancel_event=self.event)
        self.assertNotIn("uncommented-tool-fact", json.dumps(self.sent[-1]))
        self.assertEqual(sum(item.get("type") == "compaction" for item in self.sent[-1]["input"]), 1)
        self.assertEqual(sum(event["type"] == "context_replace" for event in self.session.transcript_items), 2)

    async def test_bad_checkpoint_responses_leave_context_uninstalled(self):
        for mode in ["missing", "duplicate", "empty", "incomplete"]:
            self.mode = mode
            with self.subTest(mode=mode), self.assertRaises(protocols.ProtocolError):
                await loki.compact_context_async(cancel_event=self.event)
            self.assertIs(self.session.transcript_items, self.before_archive)
            self.assertEqual(self.session.transcript_items, self.before)

    async def test_stale_model_history_and_cancelled_results_are_not_installed(self):
        for change in ["model", "history", "cancel", "active-edit"]:
            original_config = copy.deepcopy(self.session.runtime_config)
            self.session.transcript_items = copy.deepcopy(self.before)
            self.before_archive = self.session.transcript_items
            self.event.clear()

            def mutate():
                if change == "model":
                    self.session.runtime_config.model = "other-model"
                elif change == "history":
                    self.session.transcript_items = list(self.session.transcript_items)
                elif change == "active-edit":
                    self.session.transcript_items[1]["content"][0]["text"] = "edited during request"
                else:
                    self.event.set()
            self.mutate = mutate
            with self.subTest(change=change), self.assertRaises(Exception) as failed:
                await loki.compact_context_async(cancel_event=self.event)
            self.assertIsInstance(failed.exception, compactions.CompactionError if change != "cancel" else recoveries.Cancelled)
            self.assertFalse(any(event["type"] == "context_replace" for event in self.session.transcript_items))
            self.session.runtime_config = original_config
        self.mutate = None

    async def test_unsaveable_or_unsettled_context_is_rejected_before_billing(self):
        with mock.patch.object(loki.files, "atomic_write_text", side_effect=OSError("cannot save")):
            with self.assertRaises(OSError):
                await loki.compact_context_async(cancel_event=self.event)
        self.assertEqual(self.sent, [])
        self.session.transcript_items.append(formats.model_response_event(
            formats.OPENAI_RESPONSES, [formats.tool_call_item("pending", "Read", {})]))
        with self.assertRaises(formats.TranscriptFormatError):
            await loki.compact_context_async(cancel_event=self.event)
        self.assertEqual(self.sent, [])

    async def test_compaction_and_autosave_cannot_overwrite_a_newer_conversation(self):
        path = self.session.chat_log_path
        newer = formats.message_item("user", "saved from another session")
        other = Session(shell_cwd=self.session.shell_cwd, response_headers=self.session.response_headers)

        def concurrent_save():
            with mock.patch.object(loki, "_DEFAULT_SESSION", other):
                loki.load_chat_log(path)
                other.transcript_items.append(newer)
                loki.mark_chat_log_dirty()
                self.assertTrue(loki.save_chat_log())

        self.mutate = concurrent_save
        with self.assertRaisesRegex(OSError, "changed on disk"):
            await loki.compact_context_async(cancel_event=self.event)
        self.assertEqual(self.session.transcript_items, self.before)
        self.session.transcript_items.append(formats.message_item("user", "unsaved local work"))
        loki.mark_chat_log_dirty()
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertFalse(loki.save_chat_log())
        self.assertIn("changed on disk", errors.getvalue())
        self.assertTrue(self.session.chat_log_dirty)
        with open(path, encoding="utf-8") as stream:
            saved, _todos, _state, _tools = savefiles.read_chat_log(stream)
        self.assertEqual(saved, self.before + [newer])

    async def test_ordinary_saves_cannot_interleave_the_revision_check_and_replace(self):
        loki.mark_chat_log_dirty()
        replace_at = loki.files.private_files.replace_at

        def publish(directory, temporary, name, **kwargs):
            # A second synchronous save of this file would wait for us. Probe
            # its lock without waiting at the actual replacement boundary.
            with savefiles.file_locks.locked_at(directory, name + '.lock', wait=False) as acquired:
                self.assertFalse(acquired)
            replace_at(directory, temporary, name, **kwargs)

        with mock.patch.object(loki.files.private_files, 'replace_at', side_effect=publish):
            self.assertTrue(loki.save_chat_log())
        self.assertEqual(savefiles.read_chat_log_snapshot(self.session.chat_log_path).events, self.before)

    async def test_different_chats_can_publish_in_the_same_directory(self):
        with tempfile.NamedTemporaryFile(dir=self.session.shell_cwd) as log:
            other = Session(shell_cwd=self.session.shell_cwd, response_headers=self.session.response_headers,
                            chat_log_path=log.name)
        other.transcript_items.append(formats.message_item('user', 'other chat'))

        def publish_other():
            with mock.patch.object(loki, '_DEFAULT_SESSION', other):
                loki.save_chat_log(events=other.transcript_items)

        loki.save_chat_log(events=self.session.transcript_items, on_published=publish_other)
        self.assertEqual(savefiles.read_chat_log_snapshot(self.session.chat_log_path).events, self.before)
        self.assertEqual(savefiles.read_chat_log_snapshot(other.chat_log_path).events, other.transcript_items)

    async def test_failed_save_and_post_publication_cancel_boundary(self):
        attribution = {"items": {"msg_before": {"input_tokens": 30}}}
        self.session.latest_usage_attribution = attribution
        writer = loki.files.atomic_write_text
        calls = []

        def save(path, content, **kwargs):
            document = json.loads(content)
            self.assertIs(self.session.transcript_items, self.before_archive)
            calls.append(document)
            if document["events"][-1].get("type") == "context_replace":
                raise OSError("candidate save failed")
            return writer(path, content, **kwargs)
        with mock.patch.object(loki.files, "atomic_write_text", side_effect=save):
            with self.assertRaisesRegex(OSError, "candidate save"):
                await loki.compact_context_async(cancel_event=self.event)
        self.assertIs(self.session.transcript_items, self.before_archive)
        self.assertEqual(self.session.transcript_items, self.before)
        self.assertEqual(self.session.latest_usage_attribution, attribution)
        calls.clear()

        def committed(path, content, **kwargs):
            save_result = writer(path, content, **kwargs)
            calls.append(content)
            if json.loads(content)["events"][-1].get("type") == "context_replace":
                self.event.set()
            return save_result
        with mock.patch.object(loki.files, "atomic_write_text", side_effect=committed):
            self.assertIn("Context compacted", await loki.compact_context_async(cancel_event=self.event))
        self.assertEqual(self.session.transcript_items[-1]["type"], "context_replace")
        self.assertIsNone(self.session.latest_usage_attribution)
        self.assertTrue(self.event.is_set())

    async def test_precompact_policy_is_strict_once_and_uses_saved_log_metadata(self):
        definition = settings.HookSettings("pre_compact", "policy", ["policy"], self.session.shell_cwd,
                                           on_error="deny", workspace_side_effects=True)
        pipeline = tool_runtime.build_hook_pipeline([definition], create_exec=loki._tool_process_creator())
        results = [{}, {"action": "deny", "message": "not now"}, {"events": []}, {"action": "unknown"}, OSError("hook failed")]
        for output in results:
            self.session.transcript_items = copy.deepcopy(self.before)
            self.before_archive = self.session.transcript_items
            self.sent.clear()
            self.event.clear()
            self.session.file_observations["hook-stale"] = "old"

            async def policy(command, payload, cwd, timeout, **kwargs):
                self.assertEqual(payload["event"], "pre_compact")
                self.assertEqual(payload["trigger"], "manual")
                self.assertEqual(payload["chat_log_path"], self.session.chat_log_path)
                self.assertNotIn("access-sentinel", json.dumps(payload))
                with open(payload["chat_log_path"], encoding="utf-8") as stream:
                    self.assertEqual(json.load(stream)["events"], self.before)
                if isinstance(output, Exception):
                    raise output
                return output
            with self.subTest(output=output), mock.patch.object(loki, "TOOL_HOOK_PIPELINE", pipeline), \
                    mock.patch.object(tool_runtime, "_run_hook_command", side_effect=policy) as runner:
                if output == {}:
                    await loki.compact_context_async(cancel_event=self.event)
                    self.assertEqual(len(self.sent), 1)
                else:
                    with self.assertRaises(Exception):
                        await loki.compact_context_async(cancel_event=self.event)
                    self.assertEqual(self.sent, [])
                self.assertEqual(runner.await_count, 1)
                self.assertEqual(self.session.file_observations, {})

    async def test_precompact_runs_once_across_prepared_transport_retry(self):
        definition = settings.HookSettings("pre_compact", "once", ["policy"], self.session.shell_cwd, on_error="deny")
        pipeline = tool_runtime.build_hook_pipeline([definition], create_exec=loki._tool_process_creator())
        attempts = []

        @contextlib.asynccontextmanager
        async def retry(method, url, **kwargs):
            attempts.append((kwargs["body"], kwargs["headers_in"]["Idempotency-Key"]))
            if len(attempts) == 1:
                raise ConnectionResetError(errno.ECONNRESET, "synthetic pre-output reset")
            async with self.streaming(method, url, **kwargs) as response:
                yield response
        with mock.patch.object(loki, "TOOL_HOOK_PIPELINE", pipeline), \
                mock.patch.object(tool_runtime, "_run_hook_command", new=mock.AsyncMock(return_value={})) as policy, \
                mock.patch.object(http_client, "async_http_stream", new=retry), \
                mock.patch.object(http_client, "HTTP_RETRY_BASE_DELAY_S", 0), \
                mock.patch.object(http_client, "HTTP_RETRY_MAX_JITTER_S", 0):
            await loki.compact_context_async(cancel_event=self.event)
            self.assertEqual(policy.await_count, 1)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(attempts[0], attempts[1])

    def enable_compaction_recovery(self, *, retry_limit=5, delay=0):
        # Observe a real configured process through its existing diagnostic pipe,
        # not a writable file in the hook's deliberately read-only filesystem.
        observed = []
        program = '''import json,sys
payload = json.load(sys.stdin)
print(json.dumps(payload), file=sys.stderr)
result = {}
if payload['event'] == 'turn_error':
    result = ({'action': 'retry', 'delay_seconds': float(sys.argv[2])}
              if payload['retry_count'] < int(sys.argv[1]) else {'action': 'finish'})
print(json.dumps(result))
'''
        command = [sys.executable, "-c", program, str(retry_limit), str(delay)]
        definitions = [settings.HookSettings(phase, name, command, self.session.shell_cwd)
                       for phase, name in [("pre_compact", "once"), ("turn_error", "retry")]]
        self.pipeline = tool_runtime.build_hook_pipeline(
            definitions, create_exec=loki._tool_process_creator(),
            stderr_reporter=lambda command, text: observed.extend(json.loads(line) for line in text.splitlines()))
        self.enterContext(mock.patch.object(loki, "TOOL_HOOK_PIPELINE", self.pipeline))
        return observed

    async def test_sampling_compaction_and_continuation_share_one_real_retry_hook_counter(self):
        observed = self.enable_compaction_recovery()
        self.idle_routing = False
        self.ordinary_outputs = [self.tool_batch()]
        requests = compactions.Requests()
        events, attempts = [], []
        counts = {"initial": 0, "compact": 0, "continuation": 0}

        def request():
            if len(self.sent) == 1:
                requests.request()
        self.mutate = request

        @contextlib.asynccontextmanager
        async def scripted(method, url, **kwargs):
            compact = json.loads(kwargs["body"])["input"][-1].get("type") == "compaction_trigger"
            stage = "compact" if compact else "initial" if not self.sent else "continuation"
            counts[stage] += 1
            attempts.append((stage, kwargs["body"], kwargs["headers_in"]["Idempotency-Key"]))
            if stage == "initial" and counts[stage] == 1:
                raise ConnectionResetError(errno.ECONNRESET, "initial node disappeared")
            if stage == "continuation" and counts[stage] == 1:
                raise model_requests.StreamingApiError(url, 503, "Unavailable", '{"error":{"message":"new node unavailable"}}')
            if compact:
                self.before = copy.deepcopy(self.session.transcript_items)
                self.mode = "missing" if counts[stage] == 1 else "valid"
            async with self.streaming(method, url, **kwargs) as response:
                yield response

        with mock.patch.object(http_client, "async_http_stream", new=scripted), contextlib.redirect_stderr(io.StringIO()):
            text = await loki.run_tool_loop_async(
                self.session.transcript_items, cancel_event=self.event, recovery=loki.make_turn_recovery(self.event),
                stream_chat=True, max_loops=2, compaction_requests=requests, on_event=events.append)
        self.assertEqual(text, "ordinary answer")
        self.assertEqual(counts, {"initial": 2, "compact": 2, "continuation": 2})
        policy = observed
        failures = [entry for entry in policy if entry["event"] == "turn_error"]
        self.assertEqual([entry["retry_count"] for entry in failures], [0, 1, 2])
        self.assertEqual([entry["error_type"] for entry in failures], ["network_error", "provider_error", "api_error"])
        self.assertTrue(all(entry["recovery_point"] == "request_replay" and not entry["output_started"] for entry in failures))
        self.assertEqual(sum(entry["event"] == "pre_compact" for entry in policy), 1)
        for stage in counts:
            pair = [entry[1:] for entry in attempts if entry[0] == stage]
            self.assertEqual(pair[0], pair[1])
        self.assertEqual(len({entry[2] for entry in attempts}), 3)
        self.assertEqual([event["call_id"] for event in events if event["type"] == "tool_result"], ["step-one", "step-two"])
        self.assertEqual([event["type"] for event in events if event["type"].startswith("compaction_")],
                         ["compaction_started", "compaction_completed"])
        self.assertEqual(sum(event["type"] == "context_replace" for event in self.session.transcript_items), 1)

    async def test_checkpoint_validation_retries_ignored_deltas_with_precompact_once(self):
        initial = copy.deepcopy(self.before)
        for mode in ["missing", "duplicate", "empty", "incomplete"]:
            with self.subTest(mode=mode):
                observed = self.enable_compaction_recovery()
                self.session.transcript_items = copy.deepcopy(initial)
                self.before_archive = self.session.transcript_items
                self.before = copy.deepcopy(initial)
                self.sent.clear()
                attempts = []

                @contextlib.asynccontextmanager
                async def repaired(method, url, **kwargs):
                    attempts.append((kwargs["body"], kwargs["headers_in"]["Idempotency-Key"]))
                    self.idle_routing = len(attempts) == 1
                    self.assertEqual(kwargs["headers_in"].get(model_requests.CODEX_TURN_STATE_HEADER),
                                     None if self.idle_routing else "operation-state")
                    self.mode = mode if len(attempts) == 1 else "valid"
                    async with self.streaming(method, url, **kwargs) as response:
                        async def chunks():
                            # No displayed assistant/thought content or history
                            # exists for these speculative provider deltas.
                            yield b'data: {"type":"response.output_text.delta","delta":"ignored text"}\n\n'
                            async for chunk in response.body:
                                yield chunk
                        yield http_client.HttpStreamResponse(url, response.status, response.reason, response.headers, chunks())

                with mock.patch.object(http_client, "async_http_stream", new=repaired), contextlib.redirect_stderr(io.StringIO()):
                    await loki.compact_context_async(cancel_event=self.event, recovery=loki.make_turn_recovery(self.event))
                self.assertEqual(attempts[0], attempts[1])
                policy = observed
                self.assertEqual([entry["event"] for entry in policy], ["pre_compact", "turn_error"])
                self.assertEqual(policy[1]["retry_count"], 0)
                self.assertFalse(policy[1]["output_started"])
                self.assertNotIn("ignored text", json.dumps(self.session.transcript_items))

    async def test_native_failed_checkpoint_diagnostics_reach_policy_for_sse_and_json(self):
        data = {"object": "response", "status": "failed", "output": [],
                "error": {"code": "server_error", "message": "Assigned cluster node failed"}}
        for streaming in [False, True]:
            with self.subTest(streaming=streaming):
                observed = self.enable_compaction_recovery(retry_limit=0)

                @contextlib.asynccontextmanager
                async def failed(method, url, **kwargs):
                    async def chunks():
                        if streaming:
                            yield b'data: {"type":"response.output_text.delta","delta":"discarded"}\n\n'
                            yield ("data: " + json.dumps({"type": "response.failed", "response": data}) + "\n\n").encode()
                        else:
                            yield json.dumps(data).encode()
                    yield http_client.HttpStreamResponse(url, 200, "OK", {
                        "content-type": "text/event-stream" if streaming else "application/json"}, chunks())

                with mock.patch.object(http_client, "async_http_stream", new=failed):
                    with self.assertRaises(protocols.ResponseApiError):
                        await loki.compact_context_async(cancel_event=self.event, recovery=loki.make_turn_recovery(self.event))
                self.assertEqual([entry["event"] for entry in observed], ["pre_compact", "turn_error"])
                self.assertEqual(observed[1]["provider_code"], "server_error")
                self.assertEqual(observed[1]["error_details"], data["error"])
                self.assertEqual(self.session.transcript_items, self.before)

    async def test_compaction_retry_decline_does_not_stack_fixed_transport_attempts(self):
        observed = self.enable_compaction_recovery(retry_limit=0)
        attempts = []

        @contextlib.asynccontextmanager
        async def failed(method, url, **kwargs):
            attempts.append(kwargs["body"])
            raise ConnectionResetError(errno.ECONNRESET, "declined by policy")
            yield

        with mock.patch.object(http_client, "async_http_stream", new=failed):
            with self.assertRaises(ConnectionResetError):
                await loki.compact_context_async(cancel_event=self.event, recovery=loki.make_turn_recovery(self.event))
        self.assertEqual(len(attempts), 1)
        self.assertEqual([entry["event"] for entry in observed], ["pre_compact", "turn_error"])
        self.assertEqual(self.session.transcript_items, self.before)

    async def test_compaction_cancel_during_retry_backoff_settles_controls_without_publication(self):
        observed = self.enable_compaction_recovery(delay=3600)
        requests = compactions.Requests()
        accepted = requests.request()
        ready = asyncio.Event()
        events = []
        notice = recoveries._retry_notice

        def waiting(*args):
            ready.set()
            return notice(*args)

        @contextlib.asynccontextmanager
        async def failed(method, url, **kwargs):
            raise ConnectionResetError(errno.ECONNRESET, "cancel during backoff")
            yield

        with mock.patch.object(http_client, "async_http_stream", new=failed), \
                mock.patch.object(recoveries, "_retry_notice", side_effect=waiting), contextlib.redirect_stderr(io.StringIO()):
            owner = asyncio.create_task(loki.run_tool_loop_async(
                self.session.transcript_items, cancel_event=self.event, recovery=loki.make_turn_recovery(self.event),
                stream_chat=True, compaction_requests=requests, on_event=events.append))
            try:
                await observe_fixture(ready.wait(), owner)
                self.event.set()
                await owner
            finally:
                self.event.set()
                owner.cancel()
                await asyncio.gather(owner, return_exceptions=True)
        self.assertEqual(accepted.result()["type"], "compaction_cancelled")
        self.assertEqual(self.session.transcript_items, self.before)
        self.assertEqual([entry["event"] for entry in observed], ["pre_compact", "turn_error"])
        self.assertIsNone(requests.pending)

    async def test_local_compaction_failures_are_never_offered_to_retry_policy(self):
        initial = copy.deepcopy(self.before)
        config = copy.deepcopy(self.session.runtime_config)
        for stage in ["initial_save", "precompact", "stale", "candidate_save", "projection", "unsupported"]:
            with self.subTest(stage=stage), contextlib.ExitStack() as patches:
                self.session.transcript_items = copy.deepcopy(initial)
                self.before_archive = self.session.transcript_items
                self.before = copy.deepcopy(initial)
                self.session.runtime_config = copy.deepcopy(config)
                self.mutate = None
                self.sent.clear()
                policy = mock.AsyncMock(return_value=recoveries.RetryDecision(0))
                recovery = recoveries.TurnRecovery(policy, self.event)
                if stage == "initial_save":
                    patches.enter_context(mock.patch.object(loki, "save_chat_log", side_effect=OSError("initial save failed")))
                elif stage == "precompact":
                    patches.enter_context(mock.patch.object(self.pipeline, "prepare_compaction", new=mock.AsyncMock(
                        side_effect=tool_runtime.HookExecutionError("gate denied"))))
                elif stage == "stale":
                    self.mutate = lambda: setattr(self.session.runtime_config, "model", "changed")
                elif stage == "candidate_save":
                    save = loki.save_chat_log

                    def saving(*args, **kwargs):
                        if kwargs.get("on_published") is not None:
                            raise OSError("candidate save failed")
                        return save(*args, **kwargs)
                    patches.enter_context(mock.patch.object(loki, "save_chat_log", side_effect=saving))
                elif stage == "projection":
                    patches.enter_context(mock.patch.object(compactions, "build_v2_window", side_effect=formats.ProjectionError("projection failed")))
                else:
                    self.session.runtime_config.model = ""
                expected = {"initial_save": OSError, "precompact": tool_runtime.HookExecutionError,
                            "stale": compactions.CompactionError, "candidate_save": OSError,
                            "projection": formats.ProjectionError, "unsupported": compactions.CompactionError}
                with self.assertRaises(expected[stage]):
                    await loki.compact_context_async(cancel_event=self.event, recovery=recovery)
                policy.assert_not_awaited()
                self.assertFalse(any(event["type"] == "context_replace" for event in self.session.transcript_items))

    async def test_idle_compaction_does_not_borrow_a_configured_turn_retry_hook(self):
        observed = self.enable_compaction_recovery(retry_limit=0)
        attempts = []

        @contextlib.asynccontextmanager
        async def retry(method, url, **kwargs):
            attempts.append(kwargs["body"])
            if len(attempts) == 1:
                raise ConnectionResetError(errno.ECONNRESET, "idle transport replay")
            async with self.streaming(method, url, **kwargs) as response:
                yield response

        with mock.patch.object(http_client, "async_http_stream", new=retry), \
                mock.patch.object(http_client, "HTTP_RETRY_BASE_DELAY_S", 0), \
                mock.patch.object(http_client, "HTTP_RETRY_MAX_JITTER_S", 0):
            await loki.compact_context_async(cancel_event=self.event)
        self.assertEqual(len(attempts), 2)
        self.assertEqual([entry["event"] for entry in observed], ["pre_compact"])

    async def test_model_change_during_gate_stops_before_remote_billing(self):
        definition = settings.HookSettings("pre_compact", "stale", ["policy"], self.session.shell_cwd, on_error="deny")
        pipeline = tool_runtime.build_hook_pipeline([definition], create_exec=loki._tool_process_creator())

        async def change(*args, **kwargs):
            self.session.runtime_config.model = "changed-during-hook"
            return {}
        with mock.patch.object(loki, "TOOL_HOOK_PIPELINE", pipeline), \
                mock.patch.object(tool_runtime, "_run_hook_command", side_effect=change):
            with self.assertRaisesRegex(compactions.CompactionError, "changed"):
                await loki.compact_context_async(cancel_event=self.event)
        self.assertEqual(self.sent, [])
        self.assertIs(self.session.transcript_items, self.before_archive)

    async def test_request_failure_and_request_cancellation_keep_previous_context(self):
        ready = asyncio.Event()
        retired = []

        @contextlib.asynccontextmanager
        async def failed(method, url, **kwargs):
            raise protocols.StreamProtocolError("provider stream failed")
            yield
        with mock.patch.object(http_client, "async_http_stream", new=failed):
            with self.assertRaises(protocols.StreamProtocolError):
                await loki.compact_context_async(cancel_event=self.event)

        @contextlib.asynccontextmanager
        async def blocked(method, url, **kwargs):
            async def chunks():
                ready.set()
                await self.event.wait()
                raise http_client.HttpRequestCancelled()
                yield
            try:
                yield http_client.HttpStreamResponse(url, 200, "OK", {"content-type": "text/event-stream"}, chunks())
            finally:
                retired.append(True)
        with mock.patch.object(http_client, "async_http_stream", new=blocked):
            operation = asyncio.create_task(loki.compact_context_async(cancel_event=self.event))
            try:
                await observe_fixture(ready.wait(), operation)
                self.event.set()
                with self.assertRaises(recoveries.Cancelled):
                    await operation
            finally:
                operation.cancel()
                await asyncio.gather(operation, return_exceptions=True)
        self.assertEqual(retired, [True])
        self.assertIs(self.session.transcript_items, self.before_archive)
        self.assertEqual(self.session.transcript_items, self.before)

    async def test_cancelled_precompact_process_is_joined_without_request(self):
        creator = loki._tool_process_creator()
        created = asyncio.Event()
        children = []

        async def create(*args, **kwargs):
            process = await creator(*args, **kwargs)
            children.append(process)
            created.set()
            return process
        definition = settings.HookSettings("pre_compact", "blocked-policy", [sys.executable, "-c",
                                           "import asyncio; asyncio.run(asyncio.Event().wait())"],
                                           self.session.shell_cwd, on_error="deny")
        pipeline = tool_runtime.build_hook_pipeline([definition], create_exec=create)
        with mock.patch.object(loki, "TOOL_HOOK_PIPELINE", pipeline):
            operation = asyncio.create_task(loki.compact_context_async(cancel_event=self.event))
            try:
                await observe_fixture(created.wait(), operation)
                self.event.set()
                with self.assertRaises(recoveries.Cancelled):
                    await operation
            finally:
                operation.cancel()
                await asyncio.gather(operation, return_exceptions=True)
        self.assertEqual(self.sent, [])
        self.assertIsNotNone(children[0].returncode)
        self.assertIs(self.session.transcript_items, self.before_archive)

    def params(self, text):
        return {"sessionId": "compact-session", "prompt": [{"type": "text", "text": text}]}

    def tui_inventory(self, **overrides):
        return loki.CredentialInventory({
            "LOKI_API_BASE": authentications.OPENAI_CHATGPT_RESPONSES_URL,
            "LOKI_PROVIDER": formats.OPENAI_RESPONSES, "LOKI_MODEL": self.session.model,
            "LOKI_CREDENTIAL_REF": authentications.CredentialRef.openai_subscription().encode(),
            "LOKI_OPENAI_REQUEST_PROFILE": json.dumps(self.session.runtime_config.chat_provider.openai_request_profile.to_dict()),
            "LOKI_STREAM": "1", **overrides}, self.broker.available())

    async def test_compact_is_advertised_and_arguments_cannot_become_model_input(self):
        with mock.patch.object(acp_commands.skills, "available", return_value=[]):
            self.assertIn("compact", [command["name"] for command in acp_commands.advertised_commands()])
        messages = []
        worker = acp_worker.Worker(self.session, messages.append)
        self.addAsyncCleanup(worker.close)
        for command in ["/compact extra", "/compact\textra"]:
            self.assertEqual(acp_commands.parse(command), ("compact", "extra"))
            messages.clear()
            await worker.handle(acps.request(1, "session/prompt", self.params(command)))
            self.assertEqual(messages, [acps.error_response(1, {"code": acps.INVALID_PARAMS, "message": "Usage: /compact"})])
        self.assertIsNone(acp_commands.parse("/compactness"))
        self.assertEqual(self.sent, [])
        self.assertEqual(self.session.transcript_items, self.before)

    async def test_acp_admission_resets_cancel_saves_command_and_keeps_staged_input(self):
        messages = []
        worker = acp_worker.Worker(self.session, messages.append)
        worker.can_report_notices = True
        self.addAsyncCleanup(worker.close)
        self.event = worker.cancel_event
        self.event.set()
        staged = object()
        worker._pending_media.append(staged)
        self.assertEqual(await worker.prompt(self.params("/compact")), {"stopReason": "end_turn"})
        self.assertFalse(self.event.is_set())
        self.assertEqual(worker._pending_media, [staged])
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(self.session.transcript_items[-1]["type"], "context_replace")
        self.assertNotIn('"text": "/compact"', json.dumps(self.session.transcript_items))
        with open(self.session.chat_log_path, encoding="utf-8") as stream:
            self.assertEqual(json.load(stream)["schema"], "day-agent.session.v5")
        self.assertIn("Context compacted", messages[-1]["params"]["update"]["title"])
        self.assertFalse(any(message.get("params", {}).get("update", {}).get("sessionUpdate") == "usage_update" for message in messages))
        worker._pending_media.clear()
        self.assertEqual(await worker.prompt(self.params("ordinary after compact")), {"stopReason": "end_turn"})
        self.assertEqual(len(self.sent), 2)

    async def test_idle_acp_compaction_timeout_reports_reason_in_updates_and_results(self):
        async def timed_out(*, on_start, **kwargs):
            on_start()
            raise TimeoutError()

        for version in [1, 2]:
            with self.subTest(version=version):
                messages = []
                worker = acp_worker.Worker(self.session, messages.append)
                worker.protocol_version = version
                worker.can_report_compaction = True
                self.addAsyncCleanup(worker.close)
                with mock.patch.object(loki, "compact_context_async", new=timed_out):
                    await worker.handle(acps.request(1, "session/prompt", self.params("/compact")))
                    if version == 2:
                        await worker._prompt_task
                reply = next(packet for packet in messages if packet.get("id") == 1)
                updates = [packet["params"]["update"] for packet in messages
                           if packet.get("method") == "session/update"]
                failure = next(update for update in updates if update.get("status") == "failed")
                self.assertIn("Context compaction failed: TimeoutError", failure["error"])
                if version == 1:
                    self.assertEqual(reply["error"]["message"], failure["error"])
                else:
                    self.assertIn("messageId", reply["result"])
                    self.assertEqual(updates[-1]["stopReason"], "error")
                    self.assertIn("TimeoutError", updates[-1]["error"]["message"])

    async def test_acp_busy_rejection_request_cancel_and_next_command_remain_usable(self):
        worker = acp_worker.Worker(self.session, lambda message: None)
        self.addAsyncCleanup(worker.close)
        self.event = worker.cancel_event
        ready, release = asyncio.Event(), asyncio.Event()

        @contextlib.asynccontextmanager
        async def held(method, url, **kwargs):
            async with self.streaming(method, url, **kwargs) as response:
                ready.set()
                await release.wait()
                yield response
        with mock.patch.object(http_client, "async_http_stream", new=held):
            operation = asyncio.create_task(worker.prompt(self.params("/compact")))
            try:
                await observe_fixture(ready.wait(), operation)
                with self.assertRaisesRegex(acps.TransportError, "already running"):
                    await worker.prompt(self.params("overlap"))
                self.event.set()
                release.set()
                self.assertEqual(await operation, {"stopReason": "cancelled"})
            finally:
                release.set()
                operation.cancel()
                await asyncio.gather(operation, return_exceptions=True)
        self.assertIs(self.session.transcript_items, self.before_archive)
        self.assertEqual(await worker.prompt(self.params("/compact")), {"stopReason": "end_turn"})

    async def test_acp_prestart_cancel_and_post_commit_cancel_have_different_outcomes(self):
        messages = []
        worker = acp_worker.Worker(self.session, messages.append)
        self.addAsyncCleanup(worker.close)
        self.event = worker.cancel_event
        await worker.handle({"jsonrpc": "2.0", "id": 1, "method": "session/prompt", "params": self.params("/compact")}, concurrent=True)
        self.event.set()
        await worker._prompt_task
        self.assertEqual([message["result"] for message in messages if message.get("id") == 1], [{"stopReason": "cancelled"}])
        self.assertEqual(self.sent, [])
        writer = loki.files.atomic_write_text

        def commit(path, content, **kwargs):
            writer(path, content, **kwargs)
            if json.loads(content)["events"][-1].get("type") == "context_replace":
                self.event.set()
        with mock.patch.object(loki.files, "atomic_write_text", side_effect=commit):
            self.assertEqual(await worker.prompt(self.params("/compact")), {"stopReason": "end_turn"})
        self.assertTrue(self.event.is_set())
        self.assertEqual(self.session.transcript_items[-1]["type"], "context_replace")

    async def test_tui_startup_control_is_noop_without_consuming_the_next_prompt(self):
        from test_loki_tool_loop import ScriptedInputSession
        outer = self

        class Inputs(ScriptedInputSession):
            async def get(inner):
                if len(inner.messages) == 3:
                    outer.before_archive = outer.session.transcript_items
                    outer.before = copy.deepcopy(outer.before_archive)
                    inner.reader.cancel_event.set()
                elif len(inner.messages) == 2:
                    outer.assertFalse(terminal_frontend._terminal_activity.turn_running)
                    outer.assertFalse(any(event["type"] == "context_replace" for event in outer.session.transcript_items))
                    outer.assertEqual(outer.sent, [])
                return await super().get()
        inputs = Inputs(["/compact", "after compact", "/quit"])
        inventory = self.tui_inventory()
        output = io.StringIO()
        with mock.patch.object(loki, "CREDENTIALS", inventory), \
                mock.patch.object(terminal_frontend, "input_session", return_value=inputs), \
                mock.patch.object(terminal_frontend.terminals, "open_terminal_stdin"), \
                mock.patch.object(terminal_frontend, "new_chat_log_path", return_value=self.session.chat_log_path), \
                mock.patch.object(terminal_frontend, "restore_output_area_after_input"), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            self.assertEqual(await terminal_frontend.async_main([], settings.Settings()), 0)
        self.assertFalse(terminal_frontend._terminal_activity.turn_running)
        self.assertEqual(len(self.sent), 1)
        self.assertIn("/compact:\nNothing to compact.\n", output.getvalue())
        self.assertNotIn("[Context compacted]", output.getvalue())
        self.assertNotIn('"text": "/compact"', json.dumps(self.session.transcript_items))
        self.assertIn("/compact", terminal_frontend.status_text())

    async def test_idle_tui_compaction_timeout_reports_reason_only_on_stderr(self):
        from test_loki_tool_loop import ScriptedInputSession
        inputs = ScriptedInputSession(["/compact", "/quit"])

        async def timed_out(*, on_start, **kwargs):
            on_start()
            raise TimeoutError()

        with mock.patch.object(loki, "CREDENTIALS", self.tui_inventory()), \
                mock.patch.object(loki, "compact_context_async", new=timed_out), \
                mock.patch.object(terminal_frontend, "input_session", return_value=inputs), \
                mock.patch.object(terminal_frontend.terminals, "open_terminal_stdin"), \
                mock.patch.object(terminal_frontend, "new_chat_log_path", return_value=self.session.chat_log_path), \
                contextlib.redirect_stdout(io.StringIO()) as stdout, contextlib.redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(await terminal_frontend.async_main([], settings.Settings()), 0)
        self.assertIn("[Compaction requested]\n", stderr.getvalue())
        self.assertNotIn("/compact:\n", stdout.getvalue())
        self.assertNotIn("[Context compacted]", stdout.getvalue())
        self.assertNotIn("Compacting context.", stdout.getvalue() + stderr.getvalue())
        self.assertNotIn("Context compaction failed:", stdout.getvalue())
        self.assertIn("[/compact: Context compaction failed: TimeoutError (errno=None, no OS message)]", stderr.getvalue())
        self.assertNotIn("\x1b", stderr.getvalue())

    async def test_tui_compaction_after_ctrl_c_runs_separately(self):
        from test_loki_tool_loop import ScriptedInputSession
        inputs = ScriptedInputSession(["/compact", "/quit"])
        inputs.reader.pending = []
        attempts = []

        async def compact(*, cancel_event, on_start, **kwargs):
            on_start()
            attempts.append(len(attempts) + 1)
            if len(attempts) == 1:
                terminals.AsyncKeyReader._queue_event(inputs.reader, terminals.KeyEvent("CTRL_C"))
                self.assertTrue(inputs.on_submit("/compact"))
                self.assertTrue(cancel_event.is_set())
                raise recoveries.Cancelled()
            self.assertFalse(cancel_event.is_set())
            return "Context compacted."

        with mock.patch.object(loki, "CREDENTIALS", self.tui_inventory()), \
                mock.patch.object(loki, "compact_context_async", new=compact), \
                mock.patch.object(terminal_frontend, "input_session", return_value=inputs), \
                mock.patch.object(terminal_frontend.terminals, "open_terminal_stdin"), \
                mock.patch.object(terminal_frontend, "new_chat_log_path", return_value=self.session.chat_log_path), \
                contextlib.redirect_stdout(io.StringIO()) as output, contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(await terminal_frontend.async_main([], settings.Settings()), 0)
        self.assertEqual(attempts, [1, 2])
        self.assertEqual(errors.getvalue().count("[Compaction requested]\n"), 2)
        self.assertEqual(errors.getvalue().count("[Context compaction cancelled.]\n"), 1)
        self.assertEqual(errors.getvalue().count("[Context compacted]\n"), 1)
        self.assertNotIn("/compact:\n", output.getvalue())

    async def test_tui_reports_a_pending_compaction_when_the_turn_aborts(self):
        from test_loki_tool_loop import ScriptedInputSession
        inputs = ScriptedInputSession(["work", "/quit"])

        @contextlib.asynccontextmanager
        async def fail(method, url, **kwargs):
            self.assertTrue(inputs.on_submit("/compact"))
            raise model_requests.StreamingApiError(url, 400, "Bad Request", "synthetic sampling rejection")
            yield

        with mock.patch.object(loki, "CREDENTIALS", self.tui_inventory()), \
                mock.patch.object(http_client, "async_http_stream", new=fail), \
                mock.patch.object(terminal_frontend, "input_session", return_value=inputs), \
                mock.patch.object(terminal_frontend.terminals, "open_terminal_stdin"), \
                mock.patch.object(terminal_frontend, "new_chat_log_path", return_value=self.session.chat_log_path), \
                contextlib.redirect_stdout(io.StringIO()) as output, contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(await terminal_frontend.async_main([], settings.Settings()), 0)
        self.assertNotIn("[Compaction requested]", output.getvalue())
        self.assertIn("[Compaction requested]\n", errors.getvalue())
        self.assertIn("The turn ended before context compaction could run.", errors.getvalue())

    async def _automatic_terminal_queue(self, *, failure):
        from test_loki_tool_loop import ScriptedInputSession
        inputs = ScriptedInputSession([])
        inputs.user_messages = terminals.UserMessageQueue()
        inputs.user_messages.put_nowait("first task")
        self.idle_routing = False
        self.mode = "missing" if failure else "valid"
        self.pipeline.turn_end_hooks = [object()]
        ready, release = asyncio.Event(), asyncio.Event()
        self.pipeline.finish_turn = mock.AsyncMock(side_effect=lambda payload: self.assertTrue(release.is_set()))
        output, errors = io.StringIO(), io.StringIO()

        @contextlib.asynccontextmanager
        async def hold(method, url, **kwargs):
            if json.loads(kwargs["body"])["input"][-1].get("type") == "compaction_trigger":
                self.before_archive = self.session.transcript_items
                self.before = copy.deepcopy(self.before_archive)
                ready.set()
                await release.wait()
            async with self.streaming(method, url, **kwargs) as response:
                yield response

        with mock.patch.object(loki, "CREDENTIALS", self.tui_inventory(LOKI_CONTEXT_WINDOW="1000")), \
                mock.patch.object(terminal_frontend, "input_session", return_value=inputs), \
                mock.patch.object(terminal_frontend.terminals, "open_terminal_stdin"), \
                mock.patch.object(terminal_frontend, "new_chat_log_path", return_value=self.session.chat_log_path), \
                mock.patch.object(terminal_frontend, "restore_output_area_after_input"), \
                mock.patch.object(http_client, "async_http_stream", new=hold), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            owner = asyncio.create_task(terminal_frontend.async_main([], self.opt_in))
            try:
                await observe_fixture(ready.wait(), owner)
                self.assertTrue(terminal_frontend._terminal_activity.compaction_running)
                self.assertIn("[Auto-compacting context at 85%]", errors.getvalue())
                self.pipeline.finish_turn.assert_not_awaited()
                for prompt in ["second task", "third task", "/quit"]:
                    inputs.user_messages.put_nowait(prompt)
                self.assertEqual(inputs.user_messages.message_count, 3)
                self.assertEqual(len(self.sent), 1)
                release.set()
                self.assertEqual(await owner, 0)
            finally:
                release.set()
                owner.cancel()
                await asyncio.gather(owner, return_exceptions=True)
        self.assertEqual(len(self.sent), 4)
        self.assertEqual([self.sent[i]["input"][-1]["content"][0]["text"] for i in [0, 2, 3]],
                         ["first task", "second task", "third task"])
        self.assertEqual(errors.getvalue().count("Context compaction failed:"), int(failure))
        self.assertEqual([call.args[0]["reason"] for call in self.pipeline.finish_turn.await_args_list], ["completed"] * 3)
        self.assertEqual(self.pipeline.finish_turn.await_args_list[0].args[0]["text"], "ordinary answer")
        self.assertEqual(inputs.user_messages.message_count, 0)

    async def test_automatic_terminal_queue_resumes_after_success(self):
        await self._automatic_terminal_queue(failure=False)

    async def test_automatic_terminal_queue_resumes_after_maintenance_failure(self):
        await self._automatic_terminal_queue(failure=True)

    async def test_terminal_subscription_uses_text_without_user_opt_in(self):
        await self._tui_running_control(use_text=True)

    async def _tui_running_control(self, failure=False, *, compaction_retries=0, use_text=False):
        from test_loki_tool_loop import ScriptedInputSession
        inputs = ScriptedInputSession(["perform work", "/quit"])
        self.idle_routing = False
        self.ordinary_outputs = [self.tool_batch()]
        if use_text:
            self.ordinary_outputs.append(self.recap())
        configuration = settings.Settings() if use_text else self.opt_in
        self.mode = "missing" if failure else "valid"
        self.pipeline.turn_end_hooks = [object()]
        self.pipeline.finish_turn = mock.AsyncMock()
        inventory = self.tui_inventory()
        output = io.StringIO()
        errors = io.StringIO()

        def receive():
            if len(self.sent) == 1:
                self.before_archive = self.session.transcript_items
                self.assertTrue(inputs.on_submit("/compact"))
                self.assertTrue(inputs.on_submit("/compact"))
                self.assertFalse(terminal_frontend._terminal_activity.compaction_running)
        self.mutate = receive

        @contextlib.asynccontextmanager
        async def inspect(method, url, **kwargs):
            last = json.loads(kwargs["body"])["input"][-1]
            compact = formats.item_text(last) == compactions.SUMMARY_PROMPT if use_text else last.get("type") == "compaction_trigger"
            self.assertEqual(terminal_frontend._terminal_activity.compaction_running, compact)
            if compact:
                self.assertEqual(self.session.transcript_items[-1]["type"], "tool_result")
                self.before = copy.deepcopy(self.session.transcript_items)
            async with self.streaming(method, url, **kwargs) as response:
                yield response

        with mock.patch.object(loki, "CREDENTIALS", inventory), \
                mock.patch.object(terminal_frontend, "input_session", return_value=inputs), \
                mock.patch.object(terminal_frontend.terminals, "open_terminal_stdin"), \
                mock.patch.object(terminal_frontend, "new_chat_log_path", return_value=self.session.chat_log_path), \
                mock.patch.object(terminal_frontend, "restore_output_area_after_input"), \
                mock.patch.object(http_client, "async_http_stream", new=inspect), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            self.assertEqual(await terminal_frontend.async_main([], configuration), 0)
        self.assertEqual(len(self.sent), (2 if failure else 3) + compaction_retries)
        if use_text:
            self.assertIn(compactions.SUMMARY_PROMPT, output.getvalue())
            self.assertNotIn("compaction_trigger", json.dumps(self.sent))
        self.assertEqual(self.pipeline.finish_turn.await_count, 1)
        self.assertEqual(self.pipeline.finish_turn.call_args.args[0]["reason"], "error" if failure else "completed")
        self.assertIs(self.session.transcript_items, self.before_archive)
        self.assertIn("[Compaction already requested]\n", errors.getvalue())
        self.assertNotIn("/compact:\n", output.getvalue())
        self.assertNotIn('"text": "/compact"', json.dumps(self.session.transcript_items))
        self.assertFalse(terminal_frontend._terminal_activity.turn_running)
        self.assertFalse(terminal_frontend._terminal_activity.compaction_running)
        with open(self.session.chat_log_path, encoding="utf-8") as stream:
            saved, _todos, _state, _tools = savefiles.read_chat_log(stream)
        self.assertNotIn("Context compaction failed:", output.getvalue())
        if failure:
            self.assertFalse(any(event["type"] == "context_replace" for event in saved))
            self.assertEqual(errors.getvalue().count("Context compaction failed: "), 1)
            self.assertIn("did not return exactly one checkpoint", errors.getvalue())
        else:
            self.assertEqual(errors.getvalue().count("[Context compacted]\n"), 1)
            self.assertNotIn("[Context compacted]", output.getvalue())
            self.assertEqual(sum(event["type"] == "context_replace" for event in saved), 1)
            self.assertEqual(formats.item_text(formats.active_events(saved)[-1]), "ordinary answer")

    async def test_tui_compaction_recovery_keeps_status_active_and_finalizes_once(self):
        observed = self.enable_compaction_recovery()
        streaming = self.streaming
        attempts = 0

        @contextlib.asynccontextmanager
        async def repaired(method, url, **kwargs):
            nonlocal attempts
            if json.loads(kwargs["body"])["input"][-1].get("type") == "compaction_trigger":
                attempts += 1
                self.mode = "missing" if attempts == 1 else "valid"
            async with streaming(method, url, **kwargs) as response:
                yield response

        with mock.patch.object(self, "streaming", new=repaired):
            await self._tui_running_control(compaction_retries=1)
        self.assertEqual([entry["event"] for entry in observed], ["pre_compact", "turn_error"])

    async def test_tui_receipt_during_sampling_coalesces_and_saves_same_turn_continuation(self):
        await self._tui_running_control()

    async def test_tui_compaction_failure_notifies_once_stops_sampling_and_returns_to_input(self):
        await self._tui_running_control(failure=True)

    async def test_retained_only_active_window_noops_even_with_archived_tool_history(self):
        retained = copy.deepcopy(self.before[:2])
        self.session.transcript_items.append(formats.context_replace_event(retained))
        original = copy.deepcopy(self.session.transcript_items)
        with mock.patch.object(loki, "save_chat_log") as save, \
                mock.patch.object(self.pipeline, "prepare_compaction", new=mock.AsyncMock()) as policy:
            self.assertEqual(await loki.compact_context_async(cancel_event=self.event), "Nothing to compact.")
            save.assert_not_called()
            policy.assert_not_called()
        self.assertEqual(self.session.transcript_items, original)
        self.assertEqual(self.sent, [])

    async def test_post_publication_close_error_keeps_disk_and_live_selection_together(self):
        writer = loki.files.atomic_write_text
        close = loki.files.private_files.close
        replace_at = loki.files.private_files.replace_at
        state = {"candidate": False, "published": False, "raised": False}

        def writing(path, content, **kwargs):
            state["candidate"] = json.loads(content)["events"][-1].get("type") == "context_replace"
            state["published"] = False
            return writer(path, content, **kwargs)

        def replacing(*args, on_published=None):
            def published():
                state["published"] = True
                on_published()
            replace_at(*args, on_published=published)

        def closing(handle):
            close(handle)
            if state["candidate"] and state["published"] and not state["raised"]:
                state["raised"] = True
                raise OSError("close failed after replacement")

        with mock.patch.object(loki.files, "atomic_write_text", side_effect=writing), \
                mock.patch.object(loki.files.private_files, "replace_at", side_effect=replacing), \
                mock.patch.object(loki.files.private_files, "close", side_effect=closing), \
                contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertIn("Context compacted", await loki.compact_context_async(cancel_event=self.event))
        self.assertIn("close failed after replacement", errors.getvalue())
        self.assertTrue(state["raised"])
        self.assertIs(self.session.transcript_items, self.before_archive)
        self.assertEqual(self.session.transcript_items[-1]["type"], "context_replace")
        self.assertFalse(self.session.chat_log_dirty)
        self.assertIsNone(self.session.context_snapshot(live=True).usage)
        with open(self.session.chat_log_path, encoding="utf-8") as stream:
            saved, _todos, _state, _tools = savefiles.read_chat_log(stream)
        self.assertEqual(saved, self.session.transcript_items)

    async def test_same_turn_continues_when_rename_cleanup_fails_after_commit(self):
        self.idle_routing = False
        self.ordinary_outputs = [self.tool_batch()]
        requests = compactions.Requests()
        events = []
        writer = loki.files.atomic_write_text
        replace_at = loki.files.private_files.replace_at
        candidate = False

        def request_during_sampling():
            if len(self.sent) == 1:
                requests.request()

        def on_event(event):
            events.append(event)
            if event["type"] == "tool_result":
                self.before = copy.deepcopy(self.session.transcript_items)

        self.mutate = request_during_sampling

        def writing(path, content, **kwargs):
            nonlocal candidate
            candidate = json.loads(content)["events"][-1].get("type") == "context_replace"
            return writer(path, content, **kwargs)

        def rename_then_fail(directory, temporary, name, *, on_published=None):
            replace_at(directory, temporary, name, on_published=on_published)
            if candidate:
                raise OSError("rename primitive cleanup failed")

        with mock.patch.object(loki.files, "atomic_write_text", side_effect=writing), \
                mock.patch.object(loki.files.private_files, "replace_at", side_effect=rename_then_fail), \
                contextlib.redirect_stderr(io.StringIO()) as errors:
            text = await loki.run_tool_loop_async(
                self.session.transcript_items, cancel_event=self.event, stream_chat=True,
                on_event=on_event, compaction_requests=requests)
        self.assertEqual(text, "ordinary answer")
        self.assertEqual(len(self.sent), 3)
        self.assertEqual(sum(item.get("type") == "compaction" for item in self.sent[-1]["input"]), 1)
        self.assertIn("rename primitive cleanup failed", errors.getvalue())
        self.assertNotIn("compaction_failed", [event["type"] for event in events])
        self.assertIs(self.session.transcript_items, self.before_archive)
        self.assertEqual(sum(event["type"] == "context_replace" for event in self.session.transcript_items), 1)
        # A second save must recognize the new revision despite the cleanup error.
        loki.mark_chat_log_dirty()
        self.assertTrue(loki.save_chat_log())
        with open(self.session.chat_log_path, encoding="utf-8") as stream:
            saved, _todos, _state, _tools = savefiles.read_chat_log(stream)
        self.assertEqual(saved, self.session.transcript_items)

    def tool_batch(self):
        return [{"type": "function_call", "call_id": call_id, "name": "TodoWrite",
                 "arguments": json.dumps({"todos": [{"content": content, "status": "pending", "priority": "high"}]})}
                for call_id, content in [("step-one", "first effect"), ("step-two", "second effect")]]

    async def test_real_loop_coalesces_at_whole_batch_boundary_and_persists_continuation(self):
        self.idle_routing = False
        self.ordinary_outputs = [self.tool_batch()]
        requests = compactions.Requests()
        accepted = []
        events = []
        initial_thinking = loki.capture_turn_settings()

        def request_during_sampling():
            if len(self.sent) == 1:
                accepted.extend([requests.request(), requests.request()])
        self.mutate = request_during_sampling

        def on_event(event):
            events.append(event)
            if event["type"] == "tool_call":
                self.assertEqual(len(self.sent), 1, "compaction must not split the tool batch")
            if event["type"] == "tool_result":
                accepted.append(requests.request())
                self.session.agent_mode = "explore"
                self.session.reasoning_retention = "preserve"
                self.before = copy.deepcopy(self.session.transcript_items)

        text = await loki.run_tool_loop_async(
            self.session.transcript_items, cancel_event=self.event,
            stream_chat=True, max_loops=2, on_event=on_event,
            thinking=initial_thinking, compaction_requests=requests)
        self.assertEqual(text, "ordinary answer")
        self.assertTrue(all(future is accepted[0] for future in accepted))
        self.assertEqual(accepted[0].result()["type"], "compaction_completed")
        self.assertIsNone(requests.pending)
        self.assertEqual(len(self.sent), 3)
        self.assertEqual(self.sent[1]["input"][-1], {"type": "compaction_trigger"})
        self.assertEqual(self.headers[1][model_requests.CODEX_TURN_STATE_HEADER], "operation-state")
        self.assertEqual(self.headers[2][model_requests.CODEX_TURN_STATE_HEADER], "operation-state")
        self.assertEqual(self.sent[0]["input"][0]["tools"], self.sent[1]["input"][0]["tools"])
        self.assertEqual(self.sent[0]["reasoning"], self.sent[1]["reasoning"])
        self.assertNotIn("uncommented-tool-fact", json.dumps(self.sent[-1]))
        self.assertIn("opaque-state", json.dumps(self.sent[-1]))
        self.assertIs(self.session.transcript_items, self.before_archive)
        self.assertEqual([event["call_id"] for event in self.session.transcript_items
                          if event.get("type") == "tool_result" and event["call_id"].startswith("step-")],
                         ["step-one", "step-two"])
        self.assertEqual(self.session.session_todos[0]["content"], "second effect")
        self.assertFalse(any(event["type"] == "max_loops" for event in events))
        self.assertEqual(self.session.agent_mode, "explore")
        self.assertIsNone(self.session.last_instructed_agent_mode)
        self.assertFalse(self.session.chat_log_dirty, "the continuation must already be on disk")
        with open(self.session.chat_log_path, encoding="utf-8") as stream:
            saved, _todos, state, _tools = savefiles.read_chat_log(stream)
        self.assertEqual(saved, self.session.transcript_items)
        self.assertEqual(state["reasoning_retention"], "preserve")
        self.assertEqual(formats.item_text(formats.active_events(saved)[-1]), "ordinary answer")

    async def _acp_control_journey(self, *, failure=False, cancel=False):
        self.idle_routing = False
        self.ordinary_outputs = [self.tool_batch()]
        self.mode = "missing" if failure else "valid"
        messages = []
        worker = acp_worker.Worker(self.session, messages.append)
        worker.can_report_compaction = True
        self.addAsyncCleanup(worker.close)
        self.event = worker.cancel_event
        self.pipeline.turn_end_hooks = [object()]
        self.pipeline.finish_turn = mock.AsyncMock()
        sampling_ready, sampling_release = asyncio.Event(), asyncio.Event()
        compact_ready, compact_release = asyncio.Event(), asyncio.Event()
        final_ready, final_release = asyncio.Event(), asyncio.Event()

        @contextlib.asynccontextmanager
        async def controlled(method, url, **kwargs):
            payload = json.loads(kwargs["body"])
            compact = payload["input"][-1].get("type") == "compaction_trigger"
            first = not self.sent
            if compact:
                self.assertEqual(self.session.transcript_items[-1]["type"], "tool_result")
                self.assertFalse(any(event["type"] == "context_replace" for event in self.session.transcript_items))
                self.before = copy.deepcopy(self.session.transcript_items)
            async with self.streaming(method, url, **kwargs) as response:
                ready, release = ((compact_ready, compact_release) if compact else
                                  (sampling_ready, sampling_release) if first else (final_ready, final_release))
                ready.set()
                await release.wait()
                yield response

        with mock.patch.object(http_client, "async_http_stream", new=controlled):
            await worker.handle({"id": 1, "method": "session/prompt", "params": self.params("do the work")}, concurrent=True)
            owner = worker._prompt_task
            try:
                await observe_fixture(sampling_ready.wait(), owner)
                staged = object()
                worker._pending_media.append(staged)
                for request_id in [2, 3]:
                    await worker.handle({"id": request_id, "method": "session/prompt", "params": self.params("/compact")}, concurrent=True)
                shared = worker.compaction_requests.pending
                self.assertIs(worker._prompt_task, owner)
                self.assertFalse(self.event.is_set())
                await worker.handle({"id": 4, "method": "session/prompt", "params": self.params("ordinary overlap")}, concurrent=True)
                self.assertIn("error", next(message for message in messages if message.get("id") == 4))
                sampling_release.set()
                await observe_fixture(compact_ready.wait(), owner)
                await worker.handle({"id": 5, "method": "session/prompt", "params": self.params("/compact")}, concurrent=True)
                self.assertIs(worker.compaction_requests.pending, shared)
                self.assertIs(worker._prompt_task, owner)
                self.assertFalse(any(message.get("id") in [1, 2, 3, 5] for message in messages))
                if cancel:
                    await worker.dispatch("session/cancel", {})
                compact_release.set()
                if not failure and not cancel:
                    await observe_fixture(final_ready.wait(), owner)
                    self.assertFalse(any(message.get("id") == 1 for message in messages))
                    self.assertEqual([message["result"] for message in messages if message.get("id") in [2, 3, 5]],
                                     [{"stopReason": "end_turn"}] * 3)
                    self.assertEqual(worker._pending_media, [staged])
                    self.assertEqual(self.pipeline.finish_turn.await_count, 0)
                    final_release.set()
                await owner
            finally:
                sampling_release.set()
                compact_release.set()
                final_release.set()
                owner.cancel()
                await asyncio.gather(owner, return_exceptions=True)
        replies = [message for message in messages if message.get("id") in [1, 2, 3, 5]]
        self.assertEqual(sorted(message["id"] for message in replies), [1, 2, 3, 5])
        self.assertEqual(self.pipeline.finish_turn.await_count, 1)
        payload = self.pipeline.finish_turn.call_args.args[0]
        expected_reason = "error" if failure else "cancelled" if cancel else "completed"
        self.assertEqual(payload["reason"], expected_reason)
        if failure:
            self.assertTrue(all("error" in message for message in replies))
            self.assertEqual(len(self.sent), 2, "failed compaction must stop further sampling")
        elif cancel:
            self.assertEqual([message["result"] for message in replies], [{"stopReason": "cancelled"}] * 4)
            self.assertEqual(len(self.sent), 2)
        else:
            self.assertEqual(len(self.sent), 3)
        updates = [message["params"]["update"] for message in messages if message.get("method") == "session/update"
                   and message["params"]["update"]["sessionUpdate"] == "compaction_update"]
        self.assertEqual([update["status"] for update in updates],
                         ["in_progress", "failed" if failure else "cancelled" if cancel else "completed"])
        self.assertEqual(updates[0]["compactionId"], updates[1]["compactionId"])
        self.assertTrue(all("summary" not in update for update in updates))
        self.assertIsNone(worker.compaction_requests.pending)
        self.assertNotIn('"text": "/compact"', json.dumps(self.session.transcript_items))
        worker._pending_media.clear()

    async def _tool_less_request(self, follow_up):
        self.idle_routing = False
        self.end_turns = [not follow_up]
        requests = compactions.Requests()
        events = []

        def request():
            if len(self.sent) == 1:
                requests.request()
        self.mutate = request

        @contextlib.asynccontextmanager
        async def inspect(method, url, **kwargs):
            if json.loads(kwargs["body"])["input"][-1].get("type") == "compaction_trigger":
                self.assertEqual(self.session.transcript_items[-1]["type"], "model_response")
                self.before = copy.deepcopy(self.session.transcript_items)
            async with self.streaming(method, url, **kwargs) as response:
                yield response

        with mock.patch.object(http_client, "async_http_stream", new=inspect):
            self.assertEqual(await loki.run_tool_loop_async(
                self.session.transcript_items, cancel_event=self.event,
                stream_chat=True, max_loops=2, on_event=events.append,
                compaction_requests=requests), "ordinary answer")
        self.assertEqual(len(self.sent), 3 if follow_up else 2)
        self.assertEqual([event["type"] for event in events if event["type"].startswith("compaction_")],
                         ["compaction_started", "compaction_completed"])
        self.assertIsNone(requests.pending)
        self.assertFalse(any(event["type"] == "max_loops" for event in events))

    async def test_cancellation_before_final_service_is_not_a_completed_turn(self):
        self.idle_routing = False
        requests = compactions.Requests()
        events = []
        accepted = []

        def on_response(turn, event):
            accepted.append(requests.request())
            self.event.set()

        try:
            self.assertEqual(await loki.run_tool_loop_async(
                self.session.transcript_items, cancel_event=self.event,
                stream_chat=True, on_event=events.append, on_response=on_response,
                compaction_requests=requests), "")
        finally:
            requests.finish_pending(cancelled=self.event.is_set())
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(accepted[0].result()["type"], "compaction_cancelled")
        self.assertEqual([event["type"] for event in events].count("response_cancelled"), 1)
        self.pipeline.turn_end_hooks = [object()]
        self.pipeline.finish_turn = mock.AsyncMock()
        await loki.run_turn_end_hooks_async(events)
        self.assertEqual(self.pipeline.finish_turn.call_args.args[0]["reason"], "cancelled")

    async def test_tool_less_continuation_services_request_in_the_same_loop(self):
        await self._tool_less_request(True)

    async def test_final_response_services_request_without_an_invented_model_sample(self):
        await self._tool_less_request(False)

    async def test_acp_control_during_actual_ask_waits_for_answer_and_whole_batch(self):
        self.idle_routing = False
        self.ordinary_outputs = [[{"type": "function_call", "call_id": "question", "name": "Ask",
                                  "arguments": json.dumps({"question": "Continue?", "options": [{"label": "Yes"}, {"label": "No"}]})},
                                 self.tool_batch()[1]]]
        messages = []
        question_ready = asyncio.Event()

        def write(message):
            messages.append(message)
            if message.get("method") == "session/request_input":
                question_ready.set()

        worker = acp_worker.Worker(self.session, write)
        worker.can_ask_user = True
        self.addAsyncCleanup(worker.close)
        self.event = worker.cancel_event

        @contextlib.asynccontextmanager
        async def inspect(method, url, **kwargs):
            if json.loads(kwargs["body"])["input"][-1].get("type") == "compaction_trigger":
                self.assertEqual(self.session.transcript_items[-1]["call_id"], "step-two")
                self.before = copy.deepcopy(self.session.transcript_items)
            async with self.streaming(method, url, **kwargs) as response:
                yield response

        with mock.patch.object(http_client, "async_http_stream", new=inspect):
            await worker.handle({"id": 1, "method": "session/prompt", "params": self.params("ask then work")}, concurrent=True)
            owner = worker._prompt_task
            try:
                await observe_fixture(question_ready.wait(), owner)
                for request_id in [2, 3]:
                    await worker.handle({"id": request_id, "method": "session/prompt", "params": self.params("/compact")}, concurrent=True)
                self.assertEqual(len(self.sent), 1)
                self.assertIs(worker._prompt_task, owner)
                reverse = next(message for message in messages if message.get("method") == "session/request_input")
                worker.resolve_reverse(reverse["id"], {"result": {"action": "answered", "answer": "Yes"}})
                await owner
            finally:
                owner.cancel()
                await asyncio.gather(owner, return_exceptions=True)
        self.assertEqual(len(self.sent), 3)
        self.assertEqual(sorted(message["id"] for message in messages if "result" in message), [1, 2, 3])
        self.assertEqual(len([event for event in self.session.transcript_items if event["type"] == "context_replace"]), 1)
        self.assertEqual(worker._reverse_requests, {})
        self.assertFalse(worker._compaction_replies)

    async def _finalization_control(self, failure):
        # Only the manual control received inside the end hook should run.
        self.session.compaction_settings = replace(self.opt_in.compaction, auto_threshold_percent=0)
        self.idle_routing = False
        self.mode = "missing" if failure else "valid"
        messages = []
        worker = acp_worker.Worker(self.session, messages.append)
        self.addAsyncCleanup(worker.close)
        self.event = worker.cancel_event
        ready, release = asyncio.Event(), asyncio.Event()
        self.pipeline.turn_end_hooks = [object()]

        async def hook(payload):
            self.assertEqual(payload["reason"], "completed")
            ready.set()
            await release.wait()
        self.pipeline.finish_turn = mock.AsyncMock(side_effect=hook)

        @contextlib.asynccontextmanager
        async def inspect(method, url, **kwargs):
            if json.loads(kwargs["body"])["input"][-1].get("type") == "compaction_trigger":
                self.assertNotIn(1, [message.get("id") for message in messages if "result" in message])
                self.before = copy.deepcopy(self.session.transcript_items)
            async with self.streaming(method, url, **kwargs) as response:
                yield response

        with mock.patch.object(http_client, "async_http_stream", new=inspect):
            await worker.handle({"id": 1, "method": "session/prompt", "params": self.params("finish normally")}, concurrent=True)
            owner = worker._prompt_task
            try:
                await observe_fixture(ready.wait(), owner)
                for request_id in [2, 3]:
                    # Inline receipt must also return, not block this input
                    # actor while the original finalization is held.
                    await worker.handle({"id": request_id, "method": "session/prompt", "params": self.params("/compact")})
                self.assertEqual(len(self.sent), 1)
                release.set()
                await owner
            finally:
                release.set()
                owner.cancel()
                await asyncio.gather(owner, return_exceptions=True)
        self.assertEqual(self.pipeline.finish_turn.await_count, 1)
        self.assertEqual(len(self.sent), 2)
        self.assertEqual([message["result"] for message in messages if message.get("id") == 1], [{"stopReason": "end_turn"}])
        controls = [message for message in messages if message.get("id") in [2, 3]]
        self.assertEqual(len(controls), 2)
        self.assertTrue(all(("error" in message) == failure for message in controls))
        self.assertEqual(messages[-1]["id"], 1, "end_turn releases the client's next queued prompt")
        self.assertIsNone(worker.compaction_requests.pending)
        self.assertFalse(worker._compaction_replies)

    async def test_control_during_turn_end_finishes_before_releasing_original_reply(self):
        await self._finalization_control(False)

    async def test_failed_idle_tail_does_not_retroactively_fail_the_completed_turn(self):
        await self._finalization_control(True)

    async def test_v1_worker_channel_correlates_controls_while_original_request_is_pending(self):
        from loki_agent import acp
        from test_acps import _LocalWorkerProcess
        self.idle_routing = False
        self.ordinary_outputs = [self.tool_batch()]
        notifications = []
        process = _LocalWorkerProcess(self.session, "compact-session", lambda message: None)
        process.worker.can_report_compaction = True
        self.event = process.worker.cancel_event
        channel = acp.WorkerChannel("compact-session", process, notifications.append)
        self.addAsyncCleanup(channel.close)
        sampling_ready, sampling_release = asyncio.Event(), asyncio.Event()
        compact_ready, compact_release = asyncio.Event(), asyncio.Event()
        final_ready, final_release = asyncio.Event(), asyncio.Event()

        @contextlib.asynccontextmanager
        async def controlled(method, url, **kwargs):
            compact = json.loads(kwargs["body"])["input"][-1].get("type") == "compaction_trigger"
            first = not self.sent
            if compact:
                self.assertEqual(self.session.transcript_items[-1]["type"], "tool_result")
                self.before = copy.deepcopy(self.session.transcript_items)
            async with self.streaming(method, url, **kwargs) as response:
                ready, release = ((compact_ready, compact_release) if compact else
                                  (sampling_ready, sampling_release) if first else (final_ready, final_release))
                ready.set()
                await release.wait()
                yield response

        controls = []
        with mock.patch.object(http_client, "async_http_stream", new=controlled):
            original = asyncio.create_task(channel.request("session/prompt", self.params("work")))
            try:
                await observe_fixture(sampling_ready.wait(), original)
                for _ in range(2):
                    forwarded = asyncio.Event()
                    control = asyncio.create_task(channel.request("session/prompt", self.params("/compact"), forwarded=forwarded))
                    controls.append(control)
                    await observe_fixture(forwarded.wait(), original)
                self.assertTrue(all(not task.done() for task in controls))
                sampling_release.set()
                await observe_fixture(compact_ready.wait(), original)
                self.assertEqual(len(channel._pending), 3)
                compact_release.set()
                await observe_fixture(final_ready.wait(), original)
                self.assertEqual(await asyncio.gather(*controls), [{"stopReason": "end_turn"}] * 2)
                self.assertFalse(original.done())
                final_release.set()
                self.assertEqual(await original, {"stopReason": "end_turn"})
            finally:
                sampling_release.set()
                compact_release.set()
                final_release.set()
                for task in [original, *controls]:
                    task.cancel()
                await asyncio.gather(original, *controls, return_exceptions=True)
        self.assertEqual(channel._pending, {})
        self.assertFalse(process.worker._compaction_replies)
        self.assertEqual(len(self.sent), 3)
        self.assertTrue(any(packet["params"]["update"]["sessionUpdate"] == "compaction_update"
                            for packet in notifications if packet.get("method") == "session/update"))
        await channel.close()
        self.assertTrue(channel._reader_task.done())
        self.assertEqual(process.returncode, 0)

    async def test_idle_setting_capture_failure_settles_joined_v1_controls(self):
        messages = []
        worker = acp_worker.Worker(self.session, messages.append)
        self.addAsyncCleanup(worker.close)
        accepted = worker.compaction_requests.request()
        worker._compaction_replies[accepted] = [2, 3]
        with mock.patch.object(loki, "capture_turn_settings", side_effect=protocols.ProtocolError("invalid admitted settings")):
            await worker._perform_idle_compaction()
        self.assertEqual(accepted.result()["type"], "compaction_failed")
        self.assertEqual(sorted(message["id"] for message in messages if "error" in message), [2, 3])
        self.assertEqual(self.sent, [])
        self.assertIsNone(worker.compaction_requests.pending)
        self.assertFalse(worker._compaction_replies)

    async def test_acp_v1_controls_join_running_turn_without_early_original_reply(self):
        await self._acp_control_journey()

    async def test_acp_v1_compaction_failure_fails_original_and_controls_and_notifies_once(self):
        await self._acp_control_journey(failure=True)

    async def test_acp_v1_cancel_settles_all_controls_without_another_operation(self):
        await self._acp_control_journey(cancel=True)

    async def _v2_control_journey(self, *, failure=False, cancel=False, compaction_retries=0, automatic=False):
        self.idle_routing = False
        self.ordinary_outputs = [self.tool_batch()]
        self.mode = "missing" if failure else "valid"
        messages = []
        worker = acp_worker.Worker(self.session, messages.append)
        worker.protocol_version = 2
        self.addAsyncCleanup(worker.close)
        self.event = worker.cancel_event
        self.pipeline.turn_end_hooks = [object()]
        self.pipeline.finish_turn = mock.AsyncMock()
        sampling_ready, sampling_release = asyncio.Event(), asyncio.Event()
        compact_ready, compact_release = asyncio.Event(), asyncio.Event()

        @contextlib.asynccontextmanager
        async def controlled(method, url, **kwargs):
            compact = json.loads(kwargs["body"])["input"][-1].get("type") == "compaction_trigger"
            first = not self.sent
            if compact:
                self.assertEqual(self.session.transcript_items[-1]["type"], "tool_result")
                self.before = copy.deepcopy(self.session.transcript_items)
            async with self.streaming(method, url, **kwargs) as response:
                if compact or first:
                    ready, release = (compact_ready, compact_release) if compact else (sampling_ready, sampling_release)
                    ready.set()
                    await release.wait()
                yield response

        with mock.patch.object(http_client, "async_http_stream", new=controlled):
            await worker.handle(acps.request(1, "session/prompt", self.params("work")))
            owner = worker._prompt_task
            try:
                await observe_fixture(sampling_ready.wait(), owner)
                if automatic:
                    # No explicit intent until both tools have completed and
                    # the 85% measurement has already started compaction.
                    sampling_release.set()
                    await observe_fixture(compact_ready.wait(), owner)
                    self.assertEqual(self.session.transcript_items[-1]["call_id"], "step-two")
                for identifier in [2, 3]:
                    await worker.handle(acps.request(identifier, "session/prompt", self.params("/compact")))
                shared = worker.compaction_requests.pending
                self.assertIs(worker._prompt_task, owner)
                self.assertEqual([message["id"] for message in messages if "result" in message], [1, 2, 3])
                sampling_release.set()
                await observe_fixture(compact_ready.wait(), owner)
                await worker.handle(acps.request(4, "session/prompt", self.params("/compact")))
                self.assertIs(worker.compaction_requests.pending, shared)
                if cancel:
                    await worker.dispatch("session/cancel", {})
                    self.assertFalse(shared.done(), "the executing operation owns its final outcome")
                compact_release.set()
                await owner
            finally:
                sampling_release.set()
                compact_release.set()
                owner.cancel()
                await asyncio.gather(owner, return_exceptions=True)
        replies = [message for message in messages if message.get("id") in [1, 2, 3, 4]]
        self.assertEqual(len(replies), 4)
        self.assertTrue(all(list(message["result"]) == ["messageId"] for message in replies))
        self.assertEqual(len({message["result"]["messageId"] for message in replies}), 4)
        updates = [message["params"]["update"] for message in messages if message.get("method") == "session/update"]
        lifecycle = [update for update in updates if update["sessionUpdate"] == "compaction_update"]
        self.assertEqual([update["status"] for update in lifecycle],
                         ["in_progress", "failed" if failure else "cancelled" if cancel else "completed"])
        self.assertEqual(lifecycle[0]["compactionId"], lifecycle[1]["compactionId"])
        usage = [update for update in updates if update["sessionUpdate"] == "usage_update"]
        if failure or cancel:
            self.assertTrue(all(update["used"] is not None for update in usage))
        else:
            self.assertEqual(usage, [{"sessionUpdate": "usage_update", "used": 850, "size": 1000},
                                     {"sessionUpdate": "usage_update", "used": None},
                                     {"sessionUpdate": "usage_update", "used": 850, "size": 1000}])
        self.assertEqual(updates[-1]["state"], "idle")
        self.assertEqual(updates[-1]["stopReason"], "error" if failure else "cancelled" if cancel else "end_turn")
        self.assertEqual(len(self.sent), (2 if failure or cancel else 3) + compaction_retries)
        self.assertEqual(self.pipeline.finish_turn.await_count, 1)
        self.assertIsNone(worker.compaction_requests.pending)
        self.assertNotIn('"text": "/compact"', json.dumps(self.session.transcript_items))
        users = [update for update in updates if update["sessionUpdate"] == "user_message_chunk"]
        self.assertEqual({update["messageId"] for update in users}, {message["result"]["messageId"] for message in replies})
        self.assertTrue(all("messageId" in update for update in updates
                            if update["sessionUpdate"] in ["agent_message_chunk", "agent_thought_chunk"]))

    async def test_automatic_batch_compaction_accepts_manual_joiners_and_finishes_once(self):
        observed = self.enable_compaction_recovery()
        await self._v2_control_journey(automatic=True)
        self.assertEqual([entry["trigger"] for entry in observed], ["automatic"])
        self.assertEqual(self.pipeline.finish_turn.call_args.args[0]["reason"], "completed")

    async def test_automatic_batch_compaction_failure_stops_continuation(self):
        await self._v2_control_journey(automatic=True, failure=True)
        self.assertEqual(self.pipeline.finish_turn.call_args.args[0]["reason"], "error")
        self.assertEqual(self.session.transcript_items[-1]["call_id"], "step-two")

    async def test_cancelling_automatic_batch_compaction_settles_joiners(self):
        await self._v2_control_journey(automatic=True, cancel=True)
        self.assertEqual(self.pipeline.finish_turn.call_args.args[0]["reason"], "cancelled")

    async def test_automatic_final_failure_does_not_invoke_turn_retry_or_lose_the_answer(self):
        observed = self.enable_compaction_recovery()
        self.idle_routing = False
        self.mode = "missing"
        self.pipeline.turn_end_hooks = [object()]
        self.pipeline.finish_turn = mock.AsyncMock()
        messages = []
        worker = acp_worker.Worker(self.session, messages.append)
        worker.can_report_notices = True
        self.addAsyncCleanup(worker.close)

        @contextlib.asynccontextmanager
        async def inspect(method, url, **kwargs):
            if json.loads(kwargs["body"])["input"][-1].get("type") == "compaction_trigger":
                self.before = copy.deepcopy(self.session.transcript_items)
            async with self.streaming(method, url, **kwargs) as response:
                yield response

        with mock.patch.object(http_client, "async_http_stream", new=inspect):
            await worker.handle(acps.request(1, "session/prompt", self.params("work")))
        self.assertEqual(len(self.sent), 2)
        self.assertEqual([entry["event"] for entry in observed], ["pre_compact"])
        self.assertEqual(observed[0]["trigger"], "automatic")
        self.assertIn("Context compaction failed", json.dumps(messages))
        self.assertEqual(messages[-1], acps.response(1, {"stopReason": "end_turn"}))
        self.pipeline.finish_turn.assert_awaited_once()
        self.assertEqual(self.pipeline.finish_turn.call_args.args[0]["text"], "ordinary answer")
        self.assertEqual(self.pipeline.finish_turn.call_args.args[0]["reason"], "completed")

    async def test_v2_compaction_recovery_preserves_single_insertion_replies_and_lifecycle(self):
        observed = self.enable_compaction_recovery()
        streaming = self.streaming
        attempts = 0

        @contextlib.asynccontextmanager
        async def repaired(method, url, **kwargs):
            nonlocal attempts
            if json.loads(kwargs["body"])["input"][-1].get("type") == "compaction_trigger":
                attempts += 1
                self.mode = "missing" if attempts == 1 else "valid"
            async with streaming(method, url, **kwargs) as response:
                yield response

        with mock.patch.object(self, "streaming", new=repaired), contextlib.redirect_stderr(io.StringIO()):
            await self._v2_control_journey(compaction_retries=1)
        self.assertEqual([entry["event"] for entry in observed], ["pre_compact", "turn_error"])

    async def test_summary_is_visible_on_terminal_and_v1_only_after_success(self):
        self.select_chat()
        messages = []
        worker = acp_worker.Worker(self.session, messages.append)
        private = "retained fact\x1b[2J"
        turn = formats.DecodedTurn([formats.message_item("assistant", f"<summary>{private}</summary>")])
        with mock.patch.object(model_requests, "async_chat_completion", return_value=turn):
            await worker.handle(acps.request(1, "session/prompt", self.params("/compact")))
        packets = [packet["params"]["update"] for packet in messages if "params" in packet]
        self.assertTrue(all(packet["sessionUpdate"] == "agent_message_chunk" for packet in packets))
        text = packets[-1]["content"]["text"]
        self.assertIn(compactions.SUMMARY_PROMPT, text)
        self.assertIn(private, text)
        record = self.session.transcript_items[-1]
        self.assertEqual(replays.classify_event(record)[0][1], text)
        self.assertIn(text, [part for _, parts in savefiles.ResumeTranscriptRenderer().presentation([record]) for _, part in parts])
        summary = formats.CompactionSummary.from_window(record["events"])
        with contextlib.redirect_stdout(io.StringIO()) as output, contextlib.redirect_stderr(io.StringIO()) as errors:
            terminal_frontend._terminal_agent_event({"type": "compaction_completed", "compaction_id": summary.compaction_id,
                                                     "summary": summary, "text": text})
        self.assertIn(compactions.SUMMARY_PROMPT, output.getvalue())
        self.assertIn("retained fact", output.getvalue())
        self.assertNotIn("\x1b[2J", output.getvalue())
        self.assertEqual(errors.getvalue().count("[Context compacted]"), 1)

    async def test_summary_save_conflict_emits_no_candidate_and_keeps_original_window(self):
        self.select_chat()
        self.configure_hooks(f"[hook.post_compact.audit]\ncwd = {self.session.shell_cwd}\ncommand.0 = audit\n")
        before = copy.deepcopy(self.session.transcript_items)
        messages = []
        worker = acp_worker.Worker(self.session, messages.append)
        worker.protocol_version = 2
        self.addAsyncCleanup(worker.close)

        async def competing_save(*args, **kwargs):
            with open(self.session.chat_log_path, "w", encoding="utf-8") as stream:
                stream.write(savefiles.serialize_chat_log([formats.message_item("user", "newer version")], [], {}))
            return formats.DecodedTurn([formats.message_item("assistant", "<summary>unpublished</summary>")])

        with mock.patch.object(model_requests, "async_chat_completion", side_effect=competing_save), \
                mock.patch.object(tool_runtime, "_run_hook_command", return_value={"message": "unpublished notice"}) as hook, \
                mock.patch.object(self.session, "report", worker._notice):
            await worker.handle(acps.request(1, "session/prompt", self.params("/compact")))
            await worker._prompt_task
        hook.assert_awaited_once()
        self.assertEqual(self.session.transcript_items, before)
        self.assertNotIn("unpublished", json.dumps(messages))
        self.assertNotIn("agent_message", [packet["params"]["update"]["sessionUpdate"] for packet in messages if "params" in packet])
        self.assertIn("newer version", json.dumps(savefiles.read_chat_log_snapshot(self.session.chat_log_path).events))
        self.assertEqual(messages[-1]["params"]["update"]["stopReason"], "error")

    async def test_v2_midturn_compaction_acks_immediately_and_coalesces_one_operation(self):
        await self._v2_control_journey()

    async def test_v2_compaction_failure_ends_foreground_without_replacing_any_insertion_ack(self):
        await self._v2_control_journey(failure=True)

    async def test_v2_cancel_during_compaction_waits_for_the_executor_outcome(self):
        await self._v2_control_journey(cancel=True)

    async def _acp_compaction_cutoff(self, version, *, prestart=False):
        messages = []
        worker = acp_worker.Worker(self.session, messages.append)
        worker.protocol_version = version
        worker.can_report_compaction = True
        self.addAsyncCleanup(worker.close)
        ready, release = asyncio.Event(), asyncio.Event()

        @contextlib.asynccontextmanager
        async def controlled(method, url, **kwargs):
            async with self.streaming(method, url, **kwargs) as response:
                if len(self.sent) == 1 and not prestart:
                    ready.set()
                    await release.wait()
                yield response

        with mock.patch.object(http_client, "async_http_stream", new=controlled):
            await worker.handle(acps.request(1, "session/prompt", self.params("/compact")), concurrent=True)
            owner = worker._prompt_task
            try:
                if not prestart:
                    await observe_fixture(ready.wait(), owner)
                await worker.dispatch("session/cancel", {})
                await worker.handle(acps.request(2, "session/prompt", self.params("/compact")), concurrent=True)
                release.set()
                await owner
            finally:
                release.set()
                owner.cancel()
                await asyncio.gather(owner, return_exceptions=True)

        self.assertEqual(len(self.sent), 1 if prestart else 2)
        self.assertEqual(sum(event["type"] == "context_replace" for event in self.session.transcript_items), 1)
        replies = [message for message in messages if message.get("id") in [1, 2]]
        self.assertEqual([reply["id"] for reply in replies], [1, 2])
        if version == 1:
            self.assertEqual([reply["result"]["stopReason"] for reply in replies], ["cancelled", "end_turn"])
        else:
            self.assertTrue(all("messageId" in reply["result"] for reply in replies))
        updates = [message["params"]["update"] for message in messages if message.get("method") == "session/update"]
        progress = [update for update in updates if update["sessionUpdate"] == "compaction_update"]
        expected = ["in_progress", "completed"] if prestart else ["in_progress", "cancelled", "in_progress", "completed"]
        self.assertEqual([update["status"] for update in progress], expected)
        self.assertEqual(progress[-2]["compactionId"], progress[-1]["compactionId"])
        if not prestart:
            self.assertNotEqual(progress[0]["compactionId"], progress[-1]["compactionId"])
        self.assertIsNone(worker.compaction_requests.pending)

    async def test_v1_compaction_admitted_after_cancel_runs_separately(self):
        await self._acp_compaction_cutoff(1)

    async def test_v1_pending_primary_compaction_cannot_consume_post_cancel_control(self):
        await self._acp_compaction_cutoff(1, prestart=True)

    async def test_v2_compaction_admitted_after_cancel_runs_separately(self):
        await self._acp_compaction_cutoff(2)

    async def test_v2_busy_ordinary_prompts_insert_then_execute_fifo_and_cancel_has_a_cutoff(self):
        messages = []
        worker = acp_worker.Worker(self.session, messages.append)
        worker.protocol_version = 2
        self.addAsyncCleanup(worker.close)
        ready, release = asyncio.Event(), asyncio.Event()
        consumed = []

        async def prompt(params, thinking, acp_message=None):
            text = worker._prompt_text(params)
            consumed.append(text)
            if text == "first":
                ready.set()
                await release.wait()
            return {"stopReason": "cancelled" if worker.cancel_event.is_set() else "end_turn"}

        with mock.patch.object(worker, "_prompt", new=prompt):
            await worker.handle(acps.request(1, "session/prompt", self.params("first")))
            owner = worker._prompt_task
            try:
                await observe_fixture(ready.wait(), owner)
                for identifier, text in [(2, "discard"), (3, "also discard")]:
                    await worker.handle(acps.request(identifier, "session/prompt", self.params(text)))
                self.assertEqual(len([message for message in messages if "result" in message]), 3)
                await worker.dispatch("session/cancel", {})
                for identifier, text in [(4, "later"), (5, "last")]:
                    await worker.handle(acps.request(identifier, "session/prompt", self.params(text)))
                release.set()
                await owner
            finally:
                release.set()
                owner.cancel()
                await asyncio.gather(owner, return_exceptions=True)
        self.assertEqual(consumed, ["first", "later", "last"])
        self.assertFalse(worker._v2_pending)
        self.assertEqual(len([message for message in messages if "result" in message]), 5)

    def configure_hooks(self, source):
        parser = settings._parser()
        parser.read_string(source)
        loki.configure_tool_hook_pipeline(settings.from_parser(parser))
        self.pipeline = loki.TOOL_HOOK_PIPELINE

    async def manual_compaction(self):
        requests = compactions.Requests()
        requests.request()
        return await requests.run(lambda started: loki.compact_context_async(cancel_event=self.event, on_start=started))

    async def test_post_compact_command_checks_summary_without_changing_context(self):
        self.select_chat()
        program = ("import json,os,sys; p=json.load(sys.stdin); s=p['summary']; "
                   "assert p['event']=='post_compact' and p['trigger']=='manual' and p['compaction_id']; "
                   "assert p['operation']=='client_summary' and p['model']=='chat-model'; "
                   "assert s['text']=='short' and s['prompt'] and s['submitted']==s['total']==5; "
                   "assert 'COMPACTION_SECRET_TOKEN' not in os.environ; "
                   "print(json.dumps({'message':'checked locally','changed_paths':['a']}))")
        self.configure_hooks(f"[hook.post_compact.audit]\ncwd = {self.session.shell_cwd}\non_error = deny\n"
                             f"command.0 = {sys.executable}\ncommand.1 = -c\ncommand.2 = {program}\n")
        turn = formats.DecodedTurn([formats.message_item("assistant", "<summary>short</summary>")])
        with mock.patch.dict(os.environ, {"COMPACTION_SECRET_TOKEN": "never pass"}), \
                mock.patch.object(self.session, "report") as report, \
                mock.patch.object(model_requests, "async_chat_completion", return_value=turn) as sample:
            outcome = await self.manual_compaction()
            self.assertEqual(outcome["type"], "compaction_completed", outcome)
            saved = savefiles.read_chat_log_snapshot(self.session.chat_log_path).events
            self.assertEqual(saved, self.session.transcript_items)
            self.assertNotIn("checked locally", json.dumps(saved))
            self.assertEqual([formats.item_text(event) for event in formats.active_events(saved)],
                             ["original instructions", "mode updated", "<summary>short</summary>", "current task"])
            self.assertEqual(self.session.file_observations, {})
            self.assertEqual((await self.manual_compaction())["text"], "Nothing to compact.")
            sample.assert_awaited_once()
            report.assert_called_once_with("post_compact.audit:", "checked locally", severity="info")

    async def test_post_compact_automatic_checkpoint_excludes_state_and_keeps_notice_local(self):
        self.configure_hooks(f"[hook.post_compact.audit]\ncwd = {self.session.shell_cwd}\ncommand.0 = audit\non_error = deny\n")
        with mock.patch.object(tool_runtime, "_run_hook_command", return_value={"message": "local notice"}) as hook, \
                mock.patch.object(self.session, "report") as report:
            await self._v2_control_journey(automatic=True)
        hook.assert_awaited_once()
        payload = hook.await_args.args[1]
        self.assertEqual(payload["trigger"], "automatic")
        self.assertEqual(payload["operation"], "remote_v2")
        self.assertIsNone(payload["summary"])
        self.assertNotIn("opaque-state", json.dumps(payload))
        self.assertNotIn("access-sentinel", json.dumps(payload))
        report.assert_any_call("post_compact.audit:", "local notice", severity="info")
        self.assertNotIn("local notice", json.dumps(self.sent))
        self.assertEqual(self.sent[2]["input"][-1]["type"], "compaction")

    async def test_post_compact_required_failure_preserves_previous_context_and_discards_notices(self):
        self.select_chat()
        original = copy.deepcopy(self.session.transcript_items)
        self.configure_hooks(f"[hook.post_compact.first]\ncommand.0 = first\ncwd = {self.session.shell_cwd}\n"
                             f"[hook.post_compact.check]\ncommand.0 = check\ncwd = {self.session.shell_cwd}\n"
                             "on_error = deny\nworkspace_side_effects = yes\n")
        turn = formats.DecodedTurn([formats.message_item("assistant", "<summary>short</summary>")])
        for failure in [{"summary": "replacement"}, {"message": 1}, {"changed_paths": "a"},
                        tool_runtime.HookExecutionError("hook exited with status 1")]:
            self.session.file_observations["before"] = "old"
            with self.subTest(failure=failure), mock.patch.object(model_requests, "async_chat_completion", return_value=turn), \
                    mock.patch.object(tool_runtime, "_run_hook_command", side_effect=[{"message": "not saved"}, failure]), \
                    mock.patch.object(self.session, "report") as report:
                outcome = await self.manual_compaction()
                self.assertEqual(outcome["type"], "compaction_failed", outcome)
                self.assertIn("'check'", str(outcome["error"]))
                self.assertEqual(self.session.transcript_items, original)
                self.assertEqual(savefiles.read_chat_log_snapshot(self.session.chat_log_path).events, original)
                self.assertEqual(self.session.file_observations, {})
                report.assert_not_called()

    async def test_post_compact_optional_failure_warns_and_runs_next_check(self):
        self.configure_hooks(f"[hook.post_compact.first]\ncommand.0 = first\ncwd = {self.session.shell_cwd}\n"
                             f"[hook.post_compact.last]\ncommand.0 = last\ncwd = {self.session.shell_cwd}\n")
        with mock.patch.object(tool_runtime, "_run_hook_command", side_effect=[{"action": "retry"}, {"message": "checked"}]), \
                mock.patch.object(self.session, "report") as report:
            outcome = await self.manual_compaction()
        self.assertEqual(outcome["type"], "compaction_completed", outcome)
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(report.call_args_list[0].kwargs["severity"], "warning")
        report.assert_called_with("post_compact.last:", "checked", severity="info")

    async def test_post_compact_skips_invalid_checkpoint_and_stops_on_staleness_or_cancellation(self):
        self.configure_hooks(f"[hook.post_compact.first]\ncommand.0 = first\ncwd = {self.session.shell_cwd}\n"
                             f"[hook.post_compact.last]\ncommand.0 = last\ncwd = {self.session.shell_cwd}\n")

        async def invalidate(*args, **kwargs):
            if hook.await_count == 1:
                self.session.transcript_items.append(formats.message_item("user", "newer work"))
                return {"message": "not saved"}
            self.event.set()
            raise tool_runtime.HookExecutionError("cancelled during check")

        with mock.patch.object(tool_runtime, "_run_hook_command", side_effect=invalidate) as hook, \
                mock.patch.object(self.session, "report") as report:
            self.mode = "missing"
            self.assertEqual((await self.manual_compaction())["type"], "compaction_failed")
            hook.assert_not_awaited()
            self.mode = "valid"
            stale = await self.manual_compaction()
            self.assertEqual(stale["type"], "compaction_failed")
            self.assertIn("changed", str(stale["error"]))
            self.assertEqual(formats.item_text(self.session.transcript_items.pop()), "newer work")
            self.assertEqual((await self.manual_compaction())["type"], "compaction_cancelled")
            self.assertEqual(hook.await_count, 2)
            report.assert_not_called()
            self.assertEqual(self.session.transcript_items, self.before)
            self.assertEqual(savefiles.read_chat_log_snapshot(self.session.chat_log_path).events, self.before)

    async def test_real_precompact_process_uses_sanitized_existing_runner(self):
        program = "import json,os,sys; p=json.load(sys.stdin); assert p['event']=='pre_compact'; assert 'COMPACTION_SECRET_TOKEN' not in os.environ; print('{}')"
        definition = settings.HookSettings("pre_compact", "real-policy", [sys.executable, "-c", program],
                                           self.session.shell_cwd, on_error="deny")
        pipeline = tool_runtime.build_hook_pipeline([definition], create_exec=loki._tool_process_creator())
        with mock.patch.dict(os.environ, {"COMPACTION_SECRET_TOKEN": "never pass"}), \
                mock.patch.object(loki, "TOOL_HOOK_PIPELINE", pipeline):
            self.assertIn("Context compacted", await loki.compact_context_async(cancel_event=self.event))
        self.assertEqual(len(self.sent), 1)


class CompactionRequestTests(unittest.IsolatedAsyncioTestCase):
    async def test_receipt_and_running_duplicates_share_outcome_without_observer_cancellation(self):
        requests = compactions.Requests()
        future = requests.request()
        self.assertIs(requests.request(), future)
        ready, release = asyncio.Event(), asyncio.Event()
        events = []

        async def operation(started):
            started()
            ready.set()
            await release.wait()
            return "done"

        async def observe():
            return await asyncio.shield(future)

        owner = asyncio.create_task(requests.run(operation, events.append))
        observer = asyncio.create_task(observe())
        try:
            await observe_fixture(ready.wait(), owner)
            self.assertIs(requests.request(), future)
            observer.cancel()
            await asyncio.gather(observer, return_exceptions=True)
            self.assertFalse(future.cancelled())
            release.set()
            self.assertEqual((await owner)["type"], "compaction_completed")
        finally:
            release.set()
            owner.cancel()
            observer.cancel()
            await asyncio.gather(owner, observer, return_exceptions=True)
        self.assertIsNone(requests.pending)
        self.assertEqual([event["type"] for event in events], ["compaction_started", "compaction_completed"])
        self.assertEqual(events[0]["compaction_id"], events[1]["compaction_id"])
        self.assertEqual(future.result()["text"], "done")
        next_request = requests.request()
        self.assertIsNot(next_request, future)
        requests.finish_pending(cancelled=True)
        self.assertEqual(next_request.result()["type"], "compaction_cancelled")

    async def test_failure_and_task_cancellation_settle_outcomes_without_exception_futures(self):
        requests = compactions.Requests()
        failed = requests.request()

        async def failure(started):
            raise compactions.CompactionError("cannot compact")

        outcome = await requests.run(failure)
        self.assertEqual(outcome["type"], "compaction_failed")
        self.assertIs(outcome, failed.result())
        ready = asyncio.Event()
        cancelled = requests.request()

        async def blocked(started):
            started()
            ready.set()
            await asyncio.Event().wait()

        owner = asyncio.create_task(requests.run(blocked))
        try:
            await observe_fixture(ready.wait(), owner)
            owner.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await owner
        finally:
            owner.cancel()
            await asyncio.gather(owner, return_exceptions=True)
        self.assertEqual(cancelled.result()["type"], "compaction_cancelled")
        self.assertIsNone(requests.pending)

    async def test_credential_denial_is_an_operation_failure_not_an_unhandled_frontend_error(self):
        requests = compactions.Requests()
        accepted = requests.request()
        error = authentications.CredentialUnavailable("credential lease unavailable")

        async def denied(started):
            raise error

        result = await requests.run(denied)
        self.assertEqual(result["type"], "compaction_failed")
        self.assertIs(result["error"], error)
        self.assertIs(accepted.result(), result)
        self.assertIsNone(requests.pending)

    def test_private_wakeup_has_no_submission_id_count_or_editable_queue_entry(self):
        queue = terminals.UserMessageQueue()
        queue.put_nowait("first")
        queue.put_nowait(terminals.CONTROL_WAKE)
        queue.put_nowait("second")
        queue.put_nowait(None)
        first, second = queue.pending_entries()
        self.assertEqual(queue.message_count, 2)
        self.assertEqual([first.id, second.id], [1, 2])
        queue.edit_text(second.id, "edited second")
        queue.move_text(first.id)
        self.assertIs(queue.get_nowait(), terminals.CONTROL_WAKE)
        self.assertEqual(queue.message_count, 2)
        self.assertEqual(queue.get_nowait(), "edited second")
        self.assertEqual(queue.get_nowait(), "first")
        self.assertIsNone(queue.get_nowait())
        self.assertEqual(queue.message_count, 0)

    def test_v1_compaction_lifecycle_is_capability_gated_and_summary_free(self):
        for kind, status in [("compaction_started", "in_progress"), ("compaction_completed", "completed"),
                             ("compaction_failed", "failed"), ("compaction_cancelled", "cancelled")]:
            event = {"type": kind, "compaction_id": "local-id", "text": "readable status"}
            self.assertEqual(acp_events.map_event("session", event, {}), [])
            typed = acp_events.map_event("session", event, {}, compaction=True)[0]["update"]
            self.assertEqual(typed["compactionId"], "local-id")
            self.assertEqual(typed["status"], status)
            self.assertNotIn("summary", typed)
            if kind == "compaction_failed":
                self.assertEqual(typed["error"], "readable status")


class PreCompactSettingsTests(unittest.TestCase):
    def test_gate_defaults_and_forbidden_tool_or_fail_open_options(self):
        base = "[hook.pre_compact.policy]\ncommand.0=policy\ncwd=.\n"
        parser = settings._parser()
        parser.read_file(io.StringIO(base))
        hook = settings.from_parser(parser).hooks[0]
        self.assertIsNone(hook.timeout_ms)
        self.assertEqual(hook.on_error, "deny")
        for extra in ["tools.0=*\n", "on_error=continue\n"]:
            parser = settings._parser()
            parser.read_file(io.StringIO(base + extra))
            with self.subTest(extra=extra), self.assertRaises(settings.HookConfigurationError):
                settings.from_parser(parser)


if __name__ == "__main__":
    unittest.main()
