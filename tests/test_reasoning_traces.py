"""Readable projection, native retention, and trace lifecycle invariants."""

import asyncio
import contextlib
import json
import unittest
from unittest import mock

from loki_agent import formats, loki, protocols, replays, savefiles, sse
from loki_agent.sessions import Session
from loki_agent import connections
from loki_agent import model_requests, recoveries


def feed(accumulator, data):
    return accumulator.feed(sse.SseEvent(event="message", data=json.dumps(data)))


def chat_turn(reasoning="thought", content="answer"):
    return formats.openai_chat_response_to_items({
        "choices": [{"message": {"role": "assistant", "content": content,
                                 "reasoning_content": reasoning}, "finish_reason": "stop"}]})


def inline_thought(text):
    return {"type": "thinking", "thinking": [{"type": "text", "text": text}]}


def response_turn(summary="summary", identity="r"):
    return formats.openai_responses_response_to_items({
        "object": "response", "status": "completed", "output": [
            {"type": "reasoning", "id": identity, "summary": [
                {"type": "summary_text", "text": summary}], "encrypted_content": "SECRET"},
            {"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": "answer"}]}]})


class ReasoningProjectionTests(unittest.TestCase):
    def test_aliases_and_opaque_details(self):
        fields = {"reasoning_content": "primary", "reasoning": "alias", "reasoning_details": [
            {"type": "reasoning.text", "text": "detail"},
            {"type": "reasoning.encrypted", "data": "SECRET"},
            {"type": "unknown", "text": "SECRET"}]}
        self.assertEqual([segment[2] for segment in formats.chat_reasoning_segments(fields)], ["primary"])
        self.assertEqual([segment[2] for segment in formats.chat_reasoning_segments(fields, source="reasoning")], ["alias"])
        self.assertEqual([segment[2] for segment in formats.chat_reasoning_segments(fields, source="reasoning_details")], ["detail"])

    def test_inline_chat_reasoning_only_replays_to_origin(self):
        thought = inline_thought("one")
        thought["thinking"].extend([{"type": "text", "text": " two"},
                                    {"type": "encrypted", "text": "SECRET"},
                                    {"type": "text", "text": {"data": "SECRET"}}, None])
        thought["signature"] = "SECRET"
        message = {"role": "assistant", "content": [thought, {"type": "text", "text": "answer"}]}
        turn = formats.openai_chat_response_to_items({"choices": [{"message": message}]})
        self.assertEqual(formats.item_text(turn.to_event()), "answer")
        self.assertEqual([text for key, kind, text in formats.reasoning_segments(turn.items)], ["one two"])
        event = turn.to_event()
        event.update(provider="gateway", model="test", endpoint="https://gateway.example/v1/chat/completions")
        origin = formats.projection_target(formats.OPENAI_CHAT, provider_id="gateway",
                                           endpoint=event["endpoint"], model="test")
        other = dict(origin, endpoint="https://other.example/v1/chat/completions")
        self.assertEqual(formats.items_to_openai_chat_messages([event], target=origin), [message])
        self.assertEqual(formats.items_to_openai_chat_messages([event], target=other),
                         [{"role": "assistant", "content": "answer"}])
        for show in [False, True]:
            rendered = savefiles.ResumeTranscriptRenderer(show_reasoning=show).presentation([event])
            replay = replays.classify_event(event, show_reasoning=show)
            for output in [rendered, replay]:
                self.assertNotIn("SECRET", str(output))
                self.assertEqual("one two" in str(output), show)

    def test_inline_chat_reasoning_is_not_a_second_copy_of_top_level_reasoning(self):
        turn = chat_turn("primary", [inline_thought("alias"), {"type": "text", "text": "answer"}])
        self.assertEqual([text for key, kind, text in formats.reasoning_segments(turn.items)], ["primary"])
        self.assertEqual(formats.item_text(turn.to_event()), "answer")

    def test_native_formats_do_not_put_reasoning_in_answers(self):
        turns = [chat_turn(), response_turn(), formats.anthropic_response_to_items({
            "type": "message", "role": "assistant", "content": [
                {"type": "thinking", "thinking": "thought", "signature": "SECRET"},
                {"type": "redacted_thinking", "data": "SECRET"},
                {"type": "text", "text": "answer"}], "stop_reason": "end_turn"})]
        for turn in turns:
            with self.subTest(protocol=turn.metadata.get("protocol")):
                self.assertEqual(formats.item_text(turn.to_event()), "answer")
                segments = formats.reasoning_segments(turn.items)
                self.assertEqual(len(segments), 1)
                self.assertNotIn("SECRET", str(segments))

    def test_replay_visibility_and_retention_are_independent(self):
        events = [response_turn("plain summary").to_event(), chat_turn().to_event()]
        hidden = savefiles.ResumeTranscriptRenderer().presentation(events)
        visible = savefiles.ResumeTranscriptRenderer(show_reasoning=True).presentation(events)
        self.assertFalse(any(kind == "reasoning" for kind, block in hidden))
        text = [value for kind, block in visible if kind == "reasoning"
                for name, value in block if name == "text"]
        replay = [block for event in events for block in replays.classify_event(event, show_reasoning=True)]
        self.assertEqual(text, [value for kind, value, key in replay if kind == "thought"])
        self.assertEqual(text, ["plain summary", "thought"])
        self.assertNotIn("SECRET", str(visible))
        self.assertIn("SECRET", str(events))
        self.assertFalse(any(kind == "thought" for kind, value, key in [block for event in events for block in replays.classify_event(event)]))


class ReasoningAccumulatorTests(unittest.TestCase):
    def test_chat_aliases_and_indexed_fragments(self):
        for field in ["reasoning_content", "reasoning", "reasoning_details"]:
            with self.subTest(field=field):
                thoughts, answers = [], []
                acc = protocols.OpenAIChatStreamAccumulator(answers.append, lambda *args: thoughts.append(args))
                for text in ["one", "two"]:
                    value = (text if field != "reasoning_details" else [
                        {"type": "reasoning.text", "index": 0, "id": "r", "text": text, "signature": "sig"}])
                    feed(acc, {"choices": [{"delta": {field: value}}]})
                feed(acc, {"choices": [{"delta": {"content": "answer"}, "finish_reason": "stop"}]})
                acc.feed(sse.SseEvent(event="message", data="[DONE]"))
                self.assertEqual(answers, ["answer"])
                self.assertEqual([value[2] for value in thoughts], ["one", "two"])
                turn = formats.openai_chat_response_to_items(acc.finish())
                self.assertEqual(formats.reasoning_segments(turn.items)[0][2], "onetwo")
                if field == "reasoning_details":
                    detail = acc.choice["message"][field][0]
                    self.assertEqual(detail["id"], "r")
                    self.assertEqual(detail["signature"], "sigsig")

    def test_chat_inline_fragments_empty_finish_and_tool_call(self):
        thoughts, answers = [], []
        acc = protocols.OpenAIChatStreamAccumulator(answers.append, lambda *args: thoughts.append(args))
        for part in [inline_thought("one"), inline_thought(" two"),
                     {"type": "text", "text": "ans"}, {"type": "text", "text": "wer"}]:
            feed(acc, {"choices": [{"delta": {"content": [part]}}]})
        self.assertEqual(answers, ["ans", "wer"])
        self.assertEqual([text for key, kind, text in thoughts], ["one", " two"])
        self.assertEqual(thoughts[0][0], thoughts[1][0])
        call = {"index": 0, "id": "abc123456", "type": "function", "function": {"name": "check", "arguments": "{}"}}
        feed(acc, {"choices": [{"delta": {"tool_calls": [call]}}]})
        feed(acc, {"choices": [{"delta": {"content": ""}, "finish_reason": "tool_calls"}],
                   "usage": {"prompt_tokens": 9, "completion_tokens": 5, "total_tokens": 14}})
        acc.feed(sse.SseEvent(event="message", data="[DONE]"))
        turn = formats.openai_chat_response_to_items(acc.finish())
        self.assertEqual(formats.item_text(turn.to_event()), "answer")
        self.assertEqual(formats.reasoning_segments(turn.items), [(thoughts[0][0], "thinking", "one two")])
        self.assertEqual(formats.items_to_openai_chat_messages([turn.to_event()])[0]["content"],
                         [inline_thought("one two"), {"type": "text", "text": "answer"}])
        self.assertEqual(formats.response_tool_calls(turn.items)[0]["call_id"], "abc123456")
        self.assertEqual(turn.metadata["usage"]["total_tokens"], 14)

    def test_chat_top_level_alias_wins_in_same_chunk_without_losing_native_content(self):
        events = []
        acc = protocols.OpenAIChatStreamAccumulator(
            events.append, lambda key, kind, text: events.append(text))
        parts = [inline_thought("alias"), {"type": "text", "text": "answer"}]
        feed(acc, {"choices": [{"delta": {"content": parts, "reasoning": "primary"}}]})
        acc.feed(sse.SseEvent(event="message", data="[DONE]"))
        self.assertEqual(events, ["primary", "answer"])
        self.assertEqual(acc.finish()["choices"][0]["message"]["content"], parts)

    def test_chat_combined_chunk_and_late_aliases(self):
        events = []
        acc = protocols.OpenAIChatStreamAccumulator(
            lambda text: events.append(("answer", text)),
            lambda key, kind, text: events.append(("thought", text)))
        feed(acc, {"choices": [{"delta": {"reasoning": "visible", "content": "answer"}}]})
        feed(acc, {"choices": [{"delta": {"reasoning_content": "alias", "reasoning_details": [
            {"type": "reasoning.text", "text": "detail"}]}}]})
        self.assertEqual(events, [("thought", "visible"), ("answer", "answer")])
        self.assertEqual(acc.reasoning_field, "reasoning")

    def test_indexed_fragments_need_not_repeat_type(self):
        thoughts = []
        acc = protocols.OpenAIChatStreamAccumulator(lambda text: None, lambda key, kind, text: thoughts.append(text))
        feed(acc, {"choices": [{"delta": {"reasoning_details": [
            {"type": "reasoning.text", "index": 0, "text": "first"}]}}]})
        feed(acc, {"choices": [{"delta": {"reasoning_details": [{"index": 0, "text": " second"}]}}]})
        self.assertEqual(thoughts, ["first", " second"])

    def test_anthropic_signatures_never_display(self):
        thoughts = []
        acc = protocols.AnthropicMessagesStreamAccumulator(lambda text: None, lambda *args: thoughts.append(args))
        feed(acc, {"type": "message_start", "message": {"role": "assistant"}})
        feed(acc, {"type": "content_block_start", "index": 0,
                   "content_block": {"type": "thinking", "thinking": "initial"}})
        feed(acc, {"type": "content_block_delta", "index": 0,
                   "delta": {"type": "thinking_delta", "thinking": " more"}})
        feed(acc, {"type": "content_block_delta", "index": 0,
                   "delta": {"type": "signature_delta", "signature": "SECRET"}})
        feed(acc, {"type": "message_stop"})
        turn = formats.anthropic_response_to_items(acc.finish())
        self.assertEqual([value[2] for value in thoughts], ["initial", " more"])
        self.assertEqual(formats.reasoning_segments(turn.items)[0][0], thoughts[0][0])
        self.assertEqual(turn.items[0]["signature"], "SECRET")

    def test_sparse_reasoning_parts_are_rejected(self):
        for index in [-1, True, 1000000000, "wrong"]:
            acc = protocols.OpenAIResponsesStreamAccumulator(lambda text: None)
            with self.subTest(index=index), self.assertRaises(protocols.StreamProtocolError):
                feed(acc, {"type": "response.reasoning_summary_text.delta", "output_index": 0,
                           "summary_index": index, "delta": "text"})

    def test_responses_fragments_and_completed_parts_are_delivered_once(self):
        thoughts = []
        acc = protocols.OpenAIResponsesStreamAccumulator(lambda text: None, lambda *args: thoughts.append(args))
        feed(acc, {"type": "response.reasoning_summary_text.delta", "item_id": "r", "output_index": 0,
                   "summary_index": 0, "delta": "first"})
        feed(acc, {"type": "response.reasoning_summary_text.done", "item_id": "r", "output_index": 0,
                   "summary_index": 0, "text": "first"})
        feed(acc, {"type": "response.reasoning_summary_part.done", "item_id": "r", "output_index": 0,
                   "summary_index": 1, "part": {"type": "summary_text", "text": "second"}})
        feed(acc, {"type": "response.completed", "response": {"output": []}})
        self.assertEqual([value[2] for value in thoughts], ["first", "second"])
        turn = formats.openai_responses_response_to_items(acc.finish())
        self.assertEqual(formats.reasoning_segments(turn.items), thoughts)

    def test_terminal_envelope_native_reasoning_is_not_discarded(self):
        acc = protocols.OpenAIResponsesStreamAccumulator(lambda text: None)
        message = {"type": "message", "id": "m", "role": "assistant",
                   "content": [{"type": "output_text", "text": "answer"}]}
        reasoning = {"type": "reasoning", "id": "r", "summary": [
            {"type": "summary_text", "text": "summary"}], "encrypted_content": "SECRET"}
        feed(acc, {"type": "response.output_item.done", "output_index": 1, "item": message})
        feed(acc, {"type": "response.completed", "response": {"output": [reasoning, message]}})
        self.assertEqual(acc.finish()["output"], [reasoning, message])


class ReasoningLifecycleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.session = Session()
        self.addCleanup(self.session.response_headers.close)
        patch = mock.patch.object(loki, "_DEFAULT_SESSION", self.session)
        patch.start()
        self.addCleanup(patch.stop)

    async def test_final_suffix_deduplicates_and_never_contaminates_answer(self):
        events, transcript = [], self.session.transcript_items

        async def chat(items, on_text_delta, *, codex_turn_state, on_reasoning_delta):
            on_reasoning_delta(("chat", "reasoning_content", 0), "thinking", "tho")
            on_text_delta("answer")
            return chat_turn("thought")

        result = await loki.run_tool_loop_async(
            self.session, chat_fn=chat, stream_chat=True, on_event=events.append,
            thinking=model_requests.TurnThinkingSettings(traces="on"))
        self.assertEqual(result, "answer")
        self.assertEqual("".join(event["text"] for event in events if event["type"] == "reasoning_delta"), "thought")
        self.assertEqual([event["content"] for event in events if event["type"] == "assistant_delta"], ["answer"])
        self.assertFalse(any(event["type"] == "assistant_message" for event in events))
        self.assertEqual(len(transcript), 1)

    async def test_answer_and_thought_spans_can_interleave(self):
        events = []

        async def chat(items, on_text_delta, *, codex_turn_state, on_reasoning_delta):
            on_text_delta("a")
            on_reasoning_delta(("chat", "reasoning_content", 0), "thinking", "thought")
            on_text_delta("b")
            return chat_turn("thought", "ab")

        await loki.run_tool_loop_async(self.session, chat_fn=chat, stream_chat=True, on_event=events.append,
                                       thinking=model_requests.TurnThinkingSettings(traces="on"))
        self.assertEqual([event["type"] for event in events], [
            "assistant_start", "assistant_delta", "assistant_end", "reasoning_start", "reasoning_delta",
            "reasoning_end", "assistant_start", "assistant_delta", "assistant_end"])

    async def test_buffered_visibility_and_item_order(self):
        turn = formats.DecodedTurn([
            formats.message_item("assistant", "before"),
            {"type": "anthropic_thinking", "thinking": "middle", "signature": "opaque"},
            formats.message_item("assistant", "after")])

        async def chat(items, *, codex_turn_state):
            return turn

        for visibility in ["off", "on"]:
            events = []
            result = await loki.run_tool_loop_async(
                self.session, chat_fn=chat, on_event=events.append,
                thinking=model_requests.TurnThinkingSettings(traces=visibility))
            self.assertEqual(result, "before\nafter")
            visible = [event.get("content", event.get("text")) for event in events
                       if event["type"] in ["assistant_message", "reasoning_delta"]]
            self.assertEqual(visible, ["before", "middle", "after"] if visibility == "on" else ["before\nafter"])

    async def test_partial_thinking_closes_without_persisting_transport_fragments(self):
        for exception in [recoveries.Cancelled(), protocols.StreamProtocolError("broken"), asyncio.CancelledError()]:
            events, transcript = [], self.session.transcript_items

            async def chat(items, on_text_delta, *, codex_turn_state, on_reasoning_delta):
                on_reasoning_delta(("chat", "reasoning_content", 0), "thinking", "partial")
                raise exception

            operation = loki.run_tool_loop_async(
                self.session, chat_fn=chat, stream_chat=True, on_event=events.append,
                thinking=model_requests.TurnThinkingSettings(traces="on"))
            if isinstance(exception, asyncio.CancelledError):
                with self.assertRaises(asyncio.CancelledError):
                    await operation
            else:
                await operation
            self.assertEqual(transcript, [])
            self.assertFalse(next(event for event in events if event["type"] == "reasoning_end")["complete"])

    async def _stream_chat(self, deltas, *, provider="gateway", traces="on"):
        self.session.runtime_config = connections.make_runtime_config(
            "https://api.mistral.ai/v1" if provider == "mistral" else "https://gateway.example/v1",
            protocols.OPENAI_CHAT, model="mistral-5-flash", provider_id=provider, stream=True)
        self.session.reasoning_traces = traces

        async def body():
            for delta in deltas:
                yield ("data: " + json.dumps({"choices": [{"delta": delta}]}) + "\n\n").encode()
            yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
            yield b'data: [DONE]\n\n'

        @contextlib.asynccontextmanager
        async def stream(method, url, **kwargs):
            yield model_requests.http_client.HttpStreamResponse(url, 200, "OK", {"content-type": "text/event-stream"}, body())

        events = []
        with mock.patch.object(model_requests.http_client, "async_http_stream", stream):
            await loki.run_tool_loop_async(self.session, stream_chat=True, on_event=events.append)
        return events

    async def test_inline_chat_reasoning_live_buffered_and_replayed_in_order(self):
        parts = [{"type": "text", "text": "before"}, inline_thought("middle"),
                 {"type": "text", "text": "after"}]
        expected = ["before", "middle", "after"]

        async def buffered(items, *, codex_turn_state):
            return chat_turn(None, parts)

        events = []
        await loki.run_tool_loop_async(self.session, chat_fn=buffered, on_event=events.append,
                                       thinking=model_requests.TurnThinkingSettings(traces="on"))
        self.assertEqual([event.get("content", event.get("text")) for event in events
                          if event["type"] in ["assistant_message", "reasoning_delta"]], expected)
        for provider in ["mistral", "gateway"]:
            with self.subTest(provider=provider):
                events = await self._stream_chat([{"content": "before"}, {"content": [parts[1]]},
                                                  {"content": "after"}, {"reasoning": "late alias"}], provider=provider)
                self.assertEqual([event.get("content", event.get("text")) for event in events
                                  if event["type"] in ["assistant_delta", "assistant_message", "reasoning_delta"]], expected)
                response = self.session.transcript_items[-1]
                self.assertEqual(formats.items_to_openai_chat_messages([response])[0]["content"], parts)
                replay = replays.classify_event(response, show_reasoning=True)
                self.assertEqual([text for kind, text, key in replay], expected)
                view = savefiles.ResumeTranscriptRenderer(show_reasoning=True).presentation([response])
                self.assertEqual([text for kind, block in view for name, text in block
                                  if name in ["text", "assistant_markdown"]], expected)

    async def test_hidden_inline_chat_reasoning_stays_out_of_answer(self):
        parts = [inline_thought("hidden"), {"type": "text", "text": "answer"}]
        events = await self._stream_chat([{"content": parts}], traces="off")
        self.assertFalse(any(event["type"].startswith("reasoning_") for event in events))
        self.assertEqual([event["content"] for event in events if event["type"] == "assistant_delta"], ["answer"])
        self.assertEqual(formats.item_text(self.session.transcript_items[0]), "answer")

    async def test_late_stream_alias_has_same_saved_replay(self):
        events = await self._stream_chat([{"reasoning": "visible"}, {"reasoning_content": "alias"}, {"content": "answer"}])
        self.assertEqual("".join(event["text"] for event in events if event["type"] == "reasoning_delta"), "visible")
        self.assertEqual(formats.reasoning_field(self.session.transcript_items[0]), "reasoning")
        replay = [block for event in self.session.transcript_items for block in replays.classify_event(event, show_reasoning=True)]
        self.assertEqual([text for kind, text, key in replay if kind == "thought"], ["visible"])
        native = formats.items_to_openai_chat_messages(self.session.transcript_items)[0]
        self.assertEqual(native["reasoning"], "visible")
        self.assertEqual(native["reasoning_content"], "alias")

    async def test_no_retry_after_thought_output(self):
        self.session.runtime_config = connections.make_runtime_config(
            "https://api.openai.com/v1", protocols.OPENAI_RESPONSES, model="gpt-5", stream=True)

        async def failed_request(*args, **kwargs):
            kwargs["on_reasoning_delta"](("responses", "r", "summary", 0), "summary", "partial")
            raise protocols.ResponseApiError("retryable", retryable=True)

        once = mock.AsyncMock(side_effect=failed_request)
        with mock.patch.object(model_requests, '_async_chat_stream_request_once', once):
            with self.assertRaises(protocols.ResponseApiError):
                await loki.async_chat_stream_request(
                    self.session.runtime_config.chat_provider.chat_url, {}, on_reasoning_delta=lambda *args: None)
        self.assertEqual(once.await_count, 1)
