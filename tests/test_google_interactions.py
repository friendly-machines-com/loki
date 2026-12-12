import asyncio
import contextlib
import json
import time
import unittest
from unittest import mock

from loki_agent import authentications as auth
from loki_agent import compactions, connections, formats, google_interactions, http_client, model_requests
from loki_agent import google_subscriptions as ultra
from loki_agent import models, protocols, recoveries, savefiles, usages
from loki_agent.credentials import CredentialInventory


MODEL = "test-gemini"


def start(index, kind, **fields):
    return {"event_type": "step.start", "index": index, "step": {"type": kind, **fields}}


def delta(index, kind, **fields):
    return {"event_type": "step.delta", "index": index, "delta": {"type": kind, **fields}}


def stop(index):
    return {"event_type": "step.stop", "index": index}


def done(status, **fields):
    return {"event_type": "interaction.completed", "interaction": {"status": status, **fields}}


def frames(events):
    return b"".join(b"event: ignored\ndata: " + json.dumps(event).encode() + b"\n\n" for event in events)


class GoogleInteractionsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        registration = mock.patch.multiple(ultra, MODEL_NAMES={MODEL: "Ultra Test", "other": "Other"},
                                           OAUTH_CLIENT_ID="test-client.apps.googleusercontent.com")
        registration.start()
        self.addCleanup(registration.stop)
        self.ref = auth.CredentialRef.google_ai_ultra()
        self.context = self.request_context()

    def config(self, *, stream=False, model=MODEL):
        return connections.make_runtime_config(ultra.QUOTA_URL, ultra.PROTOCOL, model=model,
                                               credential_ref=self.ref, provider_id=ultra.PROVIDER_ID, stream=stream)

    def request_context(self, *, stream=False):
        now = time.time()
        tokens = auth.GoogleAITokenSet(
            "synthetic-access", "synthetic-refresh", "synthetic-key", ultra.OAUTH_CLIENT_ID,
            ultra.QUOTA_SCOPE, now + 3600, now,
        )
        broker = auth.CredentialBroker()
        broker.install_google_ai_subscription(tokens, rotate=mock.AsyncMock(side_effect=AssertionError("unexpected refresh")))
        return model_requests.RequestContext(self.config(stream=stream), broker, "one", "root",
                                             mock.Mock(observer=mock.Mock(return_value=None)))

    def transport(self, body_bytes, *, status=200, media_type="text/event-stream"):
        observed = mock.Mock()

        @contextlib.asynccontextmanager
        async def open_stream(method, endpoint, **request):
            observed(method, endpoint, **request)

            async def body():
                for offset in range(0, len(body_bytes), 3):
                    yield body_bytes[offset:offset + 3]

            yield http_client.HttpStreamResponse(endpoint, status, "", {"content-type": media_type}, body())

        return open_stream, observed

    async def sample(self, events, **kwargs):
        transport, observed = self.transport(frames(events))
        context = kwargs.pop("context", self.context)
        content = kwargs.pop("content", [formats.message_item("user", "Read both files")])
        tools = kwargs.pop("tools", None)
        with mock.patch.object(http_client, "async_http_stream", transport):
            turn = await model_requests.async_chat_completion(
                content, tools, context=context, thinking=model_requests.TurnThinkingSettings(), **kwargs,
            )
        return turn, observed

    async def test_summary_uses_quota_stream_without_replaying_ambiguous_failures(self):
        active = [formats.instruction_item("Keep it concise"), formats.message_item("user", "task"),
                  formats.model_response_event(ultra.PROTOCOL, [formats.message_item("assistant", "long answer " * 100)])]
        self.assertEqual(compactions.operation(self.context, active), "client_summary")
        transport, observed = self.transport(frames([
            start(0, "model_output"), delta(0, "text", text="<summary>result</summary>"), stop(0), done("completed")]))

        async def compact():
            return await compactions.request_summary(
                self.context, active, None, model_requests.TurnThinkingSettings(), lambda: False,
                codex_turn_state=None, recovery=None, compaction_id="test", recheck=lambda: None)

        with mock.patch.object(http_client, "async_http_stream", transport):
            selected = await compact()
        self.assertEqual(formats.CompactionSummary.from_window(selected).text, "result")
        self.assertEqual(observed.call_args.args[1], ultra.QUOTA_URL)
        request = json.loads(observed.call_args.kwargs["body"])
        self.assertEqual(formats.item_text(request["input"][-1]), compactions.SUMMARY_PROMPT)
        self.assertNotIn("tools", request)
        self.assertNotIn("Idempotency-Key", observed.call_args.kwargs["headers_in"])
        active.append(formats.message_item("user", "new task"))
        rejected, attempts = self.transport(b'{}', status=413)
        with mock.patch.object(http_client, "async_http_stream", rejected), self.assertRaises(model_requests.GoogleAIQuotaError):
            await compact()
        attempts.assert_called_once()

    async def test_parallel_same_name_calls_and_signature_survive_fresh_resume(self):
        events = [formats.instruction_item("Keep it concise"), formats.message_item("user", "Read both files")]
        offered = [{"type": "function", "function": {"name": "Read", "description": "Read text", "parameters": {"type": "object"}}}]
        output = [
            start(0, "thought"), delta(0, "thought_signature", signature="opaque-"),
            delta(0, "thought_signature", signature="signature"), stop(0),
            start(1, "model_output", new_field=True), delta(1, "text", text="I’ll read both."), stop(1),
            start(2, "function_call", id="a", name="Read", arguments={}),
            start(3, "function_call", id="b", name="Read"),
            delta(2, "arguments_delta", arguments='{"file_path":'),
            delta(3, "arguments_delta", arguments='{"file_path":"b"}'),
            delta(2, "arguments_delta", arguments='"a"}'), stop(3), stop(2),
            {"event_type": "future.telemetry", "value": {"type": "safety"}},
            done("requires_action", usage={"total_input_tokens": 30, "total_cached_tokens": 12,
                                           "total_output_tokens": 4, "total_thought_tokens": 6, "new_counter": 17}),
        ]
        deltas = mock.Mock()
        turn, observed = await self.sample(output, content=events, tools=offered, on_text_delta=deltas)
        deltas.assert_not_called()  # Buffer presentation, still use the same SSE transport.
        observed.assert_called_once()
        self.assertEqual(observed.call_args.args, ("POST", ultra.QUOTA_URL))
        headers = observed.call_args.kwargs["headers_in"]
        self.assertEqual(headers["Authorization"], "Bearer synthetic-access")
        self.assertEqual(headers["Accept"], "text/event-stream")
        self.assertNotIn("DPoP", headers)
        self.assertNotIn("Idempotency-Key", headers)
        payload = json.loads(observed.call_args.kwargs["body"])
        self.assertTrue(payload["stream"])
        self.assertFalse(payload["store"])
        self.assertEqual(payload["system_instruction"], "Keep it concise")
        self.assertEqual(payload["tools"], [{"type": "function", **offered[0]["function"]}])
        self.assertTrue(turn.complete)
        calls = formats.response_tool_calls(turn.items)
        self.assertEqual([formats.tool_call_input(call) for call in calls], [{"file_path": "a"}, {"file_path": "b"}])
        self.assertNotEqual(calls[0]["call_id"], calls[1]["call_id"])
        self.assertEqual(usages.normalize_usage(ultra.PROTOCOL, turn.metadata["usage"]).used, 40)
        self.assertNotIn("new_counter", turn.metadata["usage"])
        self.assertEqual(formats.reasoning_segments(turn.items), [])

        settled = events + [turn.to_event(), formats.tool_result_for_call(calls[1], "second"),
                            formats.tool_result_for_call(calls[0], "first")]
        loaded, _todos = formats.load_log_blob(json.loads(json.dumps(formats.new_log_blob(settled, []))))
        descriptor = connections.connection_descriptor_from_config(self.config())
        inventory = CredentialInventory({}, frozenset({self.ref}))
        restored = connections.config_from_connection_descriptor(
            connections.ConnectionDescriptor.from_dict(descriptor.to_dict()), inventory)
        payload = restored.chat_provider.streaming_chat_payload(loaded, offered, MODEL)
        self.assertEqual(payload["input"][1], {"type": "thought", "signature": "opaque-signature"})
        self.assertEqual(payload["input"][-2:], [
            {"type": "function_result", "call_id": "b", "name": "Read", "result": "second"},
            {"type": "function_result", "call_id": "a", "name": "Read", "result": "first"},
        ])
        self.assertNotIn("opaque-signature", json.dumps(formats.items_to_openai_chat_messages(loaded)))
        display = savefiles.ResumeTranscriptRenderer(show_reasoning=True).presentation(loaded)
        self.assertNotIn("opaque-signature", json.dumps(display))
        with self.assertRaisesRegex(formats.ProjectionError, "another connection or model"):
            self.config(model="other").chat_provider.streaming_chat_payload(loaded, offered, "other")

    async def test_additive_events_keep_text_but_new_finish_status_never_authorizes_tools(self):
        call = [start(1, "function_call", id="a", name="Read"), stop(1)]
        text = [start(0, "model_output"), delta(0, "text", text="Known text", new_detail=123), stop(0)]
        unknown = [start(6, "future_output"), delta(6, "future_delta", text="not an action"), stop(6)]
        for status, steps, complete in [
                ("completed", text + unknown, True), ("pause_turn", text + call, False),
                ("completed", text + call, False), ("requires_action", text + call + unknown, False),
                ("requires_action", text + [start(1, "function_call", id="a", name="Read")], False)]:
            with self.subTest(status=status, complete=complete):
                turn, _ = await self.sample(steps + [done(status)])
                self.assertEqual(turn.complete, complete)
                self.assertEqual(formats.item_text(turn.to_event()), "Known text")
                self.assertEqual(formats.response_tool_calls(turn.items), [])
                if not complete:
                    policy = mock.AsyncMock(return_value=recoveries.RetryDecision(0))
                    recovery = recoveries.TurnRecovery(policy, asyncio.Event())
                    self.assertFalse(await recovery.retry(model_requests.failure_event(turn)))
                    policy.assert_not_awaited()

    async def test_malformed_argument_batch_does_not_dispatch_its_valid_peer(self):
        turn, _ = await self.sample([
            start(0, "function_call", id="a", name="Read"), stop(0),
            start(1, "function_call", id="b", name="Read"),
            delta(1, "arguments_delta", arguments='{"x":1,"x":2}'), stop(1), done("requires_action"),
        ])
        self.assertFalse(turn.complete)
        self.assertEqual(formats.response_tool_calls(turn.items), [])

    async def test_eof_does_not_infer_completion_or_retry_a_quota_request(self):
        policy = mock.AsyncMock(return_value=recoveries.RetryDecision(0))
        recovery = recoveries.TurnRecovery(policy, asyncio.Event())
        with self.assertRaisesRegex(protocols.StreamProtocolError, "without a completed interaction") as caught:
            await self.sample([start(0, "model_output"), stop(0)], recovery=recovery)
        self.assertFalse(await recovery.retry(model_requests.failure_event(caught.exception)))
        policy.assert_not_awaited()

    async def test_bare_json_cannot_bypass_terminal_event_validation(self):
        fake = {"status": "completed", "items": [formats.tool_call_item("fake", "Read")],
                "stop_reason": "tool_use", "usage": None}
        transport, observed = self.transport(json.dumps(fake).encode(), media_type="application/json")
        with mock.patch.object(http_client, "async_http_stream", transport):
            with self.assertRaisesRegex(protocols.StreamProtocolError, "did not send a response stream"):
                await model_requests.async_chat_completion(
                    [formats.message_item("user", "Read files")], None,
                    context=self.context, thinking=model_requests.TurnThinkingSettings(),
                )
        observed.assert_called_once()

    async def test_cancellation_after_live_text_wins_over_completion(self):
        cancelled = asyncio.Event()
        with self.assertRaises(recoveries.Cancelled):
            await self.sample([start(0, "model_output"), delta(0, "text", text="partial"), stop(0), done("completed")],
                              context=self.request_context(stream=True), on_text_delta=lambda _text: cancelled.set(),
                              cancel_check=cancelled.is_set)

    async def test_catalog_is_local_and_not_a_fallback_to_a_billed_key(self):
        inventory = CredentialInventory({}, frozenset({self.ref}))
        with mock.patch.object(models, "_index_cache", None), \
                mock.patch.object(models, "fetch_models_dev", side_effect=OSError("offline")):
            data, _groups = await models.ensure_index(credential_authority=self.context.credential_authority)
        entry = data[ultra.PROVIDER_ID]
        config = connections.config_from_modelsdev_selection(ultra.PROVIDER_ID, entry, entry["models"][MODEL], inventory)
        self.assertEqual(config.credential_destinations(), [ultra.QUOTA_URL])
        self.assertEqual(config.chat_provider.model_urls, [])
        self.assertIsNone(models.provider_protocol({"api": ultra.QUOTA_URL}))
        self.assertNotIn(ultra.PROVIDER_ID, models.normalize_catalog({ultra.PROVIDER_ID: entry}))
        with self.assertRaisesRegex(ValueError, "own subscription sign-in"):
            connections.make_runtime_config(ultra.QUOTA_URL, ultra.PROTOCOL, model=MODEL,
                                            credential_ref=auth.CredentialRef.environment("LOKI_API_KEY"),
                                            provider_id=ultra.PROVIDER_ID)

    def test_only_known_per_minute_rejection_is_retryable(self):
        for message, expected_code, retry in [
                ("Rate limit exceeded (limit: 100 tokens per minute)", "rate_limit", True),
                ("Rate limit exceeded (limit: 100 tokens per day)", "daily_limit", False),
                ("Rate limit exceeded (limit: 0 requests per day)", "model_not_on_plan", False),
                ("Rate limit exceeded", "rate_limit", False)]:
            with self.subTest(message=message):
                body = "data: " + json.dumps({"error": {"message": message}}) + "\n\n"
                code, _detail, retryable = google_interactions.quota_rejection(429, body)
                self.assertEqual(code, expected_code)
                self.assertEqual(retryable, retry)
