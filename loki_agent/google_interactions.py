"""Google AI Ultra's stateless Interactions quota protocol (Pi PR #12614).

The shared sampler already owns HTTP, SSE framing, and tool execution. None
of the other provider codecs can assemble indexed steps or project signed
thoughts back to this API. An assembler owns one response until completion;
only canonical output enters the transcript, never the SSE envelopes.
"""

import json
import re
import uuid
from dataclasses import dataclass, field

from . import formats, protocols, sse
from .google_subscriptions import PROTOCOL


_STEP_KINDS = {"model_output", "thought", "function_call"}


def _wire_id(value):
    return isinstance(value, str) and 0 < len(value) <= 512 and all("!" <= c <= "~" for c in value)


def _native_fields(item):
    return formats._protocol_fields(item, PROTOCOL)


def _project_text(item):
    if any(not isinstance(part, dict) or part.get("type") not in ["text", "input_text", "output_text", "refusal"]
           for part in item.get("content", [])):
        raise formats.ProjectionError("Google AI Ultra currently supports text only")
    return formats.item_text(item)


def _text_parts(text):
    return [{"type": "text", "text": text}]


def _native_response(event, target):
    # Google has no logs from before endpoint/model provenance was recorded.
    # A missing field must not select native replay through the legacy fallback.
    return (event.get("protocol") == PROTOCOL and target["protocol"] == PROTOCOL
            and event.get("status") == "completed"
            and event.get("provider") == target["provider_id"]
            and event.get("endpoint") == target["endpoint"]
            and event.get("requested_model") == target["model"])


def request_payload(events, tools, model, max_tokens, target):
    selected = formats.active_events(events)
    instructions = []
    steps = []
    calls = {}
    pending_ids = set()
    prefix = True
    for event in selected:
        kind = event.get("type")
        formats._require_checkpoint_replay(event, PROTOCOL, target)
        if kind == "message":
            role = event.get("role")
            text = _project_text(event)
            if role in ["system", "developer"]:
                if not prefix:
                    raise formats.ProjectionError("Google AI Ultra cannot replay instructions added mid-conversation")
                instructions.append(text)
                continue
            if role not in ["user", "assistant"]:
                raise formats.ProjectionError("Google AI Ultra cannot replay this message role")
            prefix = False
            if text:
                steps.append({"type": "user_input" if role == "user" else "model_output", "content": _text_parts(text)})
        elif kind == "model_response":
            prefix = False
            native = _native_response(event, target)
            for item in event["items"]:
                item_kind = item.get("type")
                if item_kind == "message":
                    text = _project_text(item)
                    if text:
                        steps.append({"type": "model_output", "content": _text_parts(text)})
                elif item_kind == formats.GOOGLE_THOUGHT and native:
                    fields = _native_fields(item)
                    signature = fields.get("signature")
                    summary = item.get("summary")
                    thought = {"type": "thought"}
                    if isinstance(signature, str) and signature:
                        thought["signature"] = signature
                    if isinstance(summary, str) and summary:
                        thought["summary"] = _text_parts(summary)
                    if len(thought) > 1:
                        steps.append(thought)
                elif formats.is_app_tool_call(item):
                    if not native:
                        raise formats.ProjectionError("Google AI Ultra cannot replay tool calls from another connection or model")
                    call_id = item.get("call_id")
                    wire_id = _native_fields(item).get("id")
                    name = item.get("name")
                    arguments = formats.tool_call_input(item)
                    if (not _wire_id(call_id) or not _wire_id(wire_id) or not _wire_id(name)
                            or call_id in calls or wire_id in pending_ids):
                        raise formats.ProjectionError("Google AI Ultra cannot match a saved tool call")
                    try:
                        _validate_arguments(arguments)
                    except (ValueError, RecursionError) as error:
                        raise formats.ProjectionError("Google AI Ultra cannot replay these tool arguments") from error
                    calls[call_id] = [wire_id, name]
                    pending_ids.add(wire_id)
                    steps.append({"type": "function_call", "id": wire_id, "name": name, "arguments": arguments})
        elif kind == "tool_result":
            if event.get("call_id") not in calls:
                raise formats.ProjectionError("Google AI Ultra cannot match a saved tool result")
            wire_id, name = calls.pop(event["call_id"])
            pending_ids.remove(wire_id)
            result = {"type": "function_result", "call_id": wire_id, "name": name, "result": _project_text(event)}
            if event.get("is_error") is True:
                result["is_error"] = True
            steps.append(result)
    if calls:
        raise formats.ProjectionError("Google AI Ultra cannot replay unfinished tool calls")
    payload = {"model": model, "input": steps, "store": False, "stream": True,
               "generation_config": {"max_output_tokens": max_tokens}}
    if instructions:
        payload["system_instruction"] = "\n\n".join(instructions)
    if tools:
        payload["tools"] = [
            {"type": "function", "name": tool["function"]["name"],
             "description": tool["function"].get("description", ""),
             "parameters": tool["function"]["parameters"]}
            for tool in tools
        ]
    return payload


def _json_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate JSON field")
        value[key] = item
    return value


def _read_content(parts):
    if not isinstance(parts, list):
        raise protocols.StreamProtocolError("Google AI Ultra sent invalid text content")
    for part in parts:
        if isinstance(part, dict) and part.get("type") == "text":
            yield part.get("text")  # The receiving step validates known text, not extensions.


def _validate_arguments(arguments):
    if not isinstance(arguments, dict):
        raise ValueError("tool arguments must be a JSON object")
    json.dumps(arguments, allow_nan=False)


@dataclass
class _Step:
    # Each index owns its text, signature or argument fragments independently
    # until step.stop. Wire IDs are kept separately for the next tool request.
    kind: str
    data: dict
    pieces: list[str] = field(default_factory=list)
    signatures: list[str] = field(default_factory=list)
    closed: bool = False
    ambiguous: bool = False

    def arguments(self):
        seed = self.data.get("arguments", {})
        if not isinstance(seed, dict) or self.ambiguous:
            raise ValueError("invalid or unsupported tool arguments")
        arguments = json.loads("".join(self.pieces), object_pairs_hook=_json_object) if self.pieces else seed
        if seed and seed != arguments:
            raise ValueError("ambiguous tool arguments")
        _validate_arguments(arguments)
        return arguments


class InteractionsStream:
    def __init__(self, on_text, on_reasoning=None):
        self._on_text = on_text
        self._on_reasoning = on_reasoning
        self._steps: dict[int, _Step] = {}
        self._interaction = None
        self._unmatched = False

    def feed(self, event):
        if event.data == "[DONE]":
            return False  # Only an interaction.completed event can settle quota inference.
        try:
            value = json.loads(event.data, object_pairs_hook=_json_object)
        except (ValueError, RecursionError) as error:
            raise protocols.StreamProtocolError("Google AI Ultra sent invalid event JSON") from error
        if not isinstance(value, dict):
            raise protocols.StreamProtocolError("Google AI Ultra sent an invalid event")
        kind = value.get("event_type")
        if kind == "error":
            raise protocols.StreamProtocolError("Google AI Ultra reported a streaming error")
        if kind == "interaction.completed":
            self._interaction = value.get("interaction")
            if not isinstance(self._interaction, dict):
                raise protocols.StreamProtocolError("Google AI Ultra sent no interaction outcome")
            return True
        if kind not in ["step.start", "step.delta", "step.stop"]:
            return False
        index = value.get("index")
        if type(index) is not int or index < 0:
            raise protocols.StreamProtocolError("Google AI Ultra sent an invalid step index")
        if kind == "step.start":
            data = value.get("step")
            if index in self._steps or not isinstance(data, dict) or not isinstance(data.get("type"), str):
                raise protocols.StreamProtocolError("Google AI Ultra sent an invalid step start")
            step = _Step(data["type"], data)
            self._steps[index] = step
            if step.kind == "model_output":
                for text in _read_content(data.get("content", [])):
                    self._text(step, index, text)
            elif step.kind == "thought":
                signature = data.get("signature")
                if signature is not None and not isinstance(signature, str):
                    raise protocols.StreamProtocolError("Google AI Ultra sent an invalid thought signature")
                if signature:
                    step.signatures.append(signature)
                for text in _read_content(data.get("summary", [])):
                    self._text(step, index, text)
            return False
        step = self._steps.get(index)
        if step is None:
            self._unmatched = True
        elif step.closed:
            # Repeated stop is harmless; a change to an already ended call is not.
            if kind == "step.delta":
                self._unmatched = True
        elif kind == "step.stop":
            step.closed = True
        else:
            self._delta(step, index, value.get("delta"))
        return False

    def _text(self, step, index, text):
        if not isinstance(text, str):
            raise protocols.StreamProtocolError("Google AI Ultra sent invalid text")
        if text:
            step.pieces.append(text)
            if step.kind == "model_output":
                self._on_text(text)
            elif self._on_reasoning is not None:
                self._on_reasoning((PROTOCOL, index), "summary", text)

    def _delta(self, step, index, delta):
        if not isinstance(delta, dict):
            if step.kind == "function_call":
                step.ambiguous = True
            return
        kind = delta.get("type")
        if step.kind == "function_call":
            arguments = delta.get("arguments")
            if kind == "arguments_delta" and isinstance(arguments, str):
                if arguments:
                    step.pieces.append(arguments)
            else:
                step.ambiguous = True
        elif step.kind == "model_output" and kind == "text":
            self._text(step, index, delta.get("text"))
        elif step.kind == "thought" and kind == "thought_summary":
            part = delta.get("content")
            for text in _read_content([part]):
                self._text(step, index, text)
        elif step.kind == "thought" and kind == "thought_signature":
            signature = delta.get("signature")
            if not isinstance(signature, str):
                raise protocols.StreamProtocolError("Google AI Ultra sent an invalid thought signature")
            step.signatures.append(signature)

    def finish(self):
        if self._interaction is None:
            raise protocols.StreamProtocolError("Google AI Ultra ended the stream without a completed interaction")
        status = self._interaction.get("status")
        calls = [step for step in self._steps.values() if step.kind == "function_call"]
        tool_turn = (status == "requires_action" and bool(calls) and not self._unmatched
                     and all(step.closed and step.kind in _STEP_KINDS for step in self._steps.values()))
        output = []
        call_ids = set()
        for index, step in sorted(self._steps.items()):
            if step.kind == "model_output" and step.pieces:
                output.append(formats.message_item("assistant", "".join(step.pieces)))
            elif step.kind == "thought" and step.closed and (step.signatures or step.pieces):
                output.append({"type": formats.GOOGLE_THOUGHT, "summary": "".join(step.pieces), "index": index,
                               "protocol_data": {PROTOCOL: {"signature": "".join(step.signatures)}}})
            elif step.kind == "function_call" and tool_turn:
                name, wire_id = step.data.get("name"), step.data.get("id")
                try:
                    if not _wire_id(wire_id) or wire_id in call_ids or not _wire_id(name):
                        raise ValueError("invalid call identity")
                    arguments = step.arguments()
                except (ValueError, RecursionError):
                    tool_turn = False
                    continue
                call_ids.add(wire_id)
                output.append(formats.tool_call_item("loki_" + uuid.uuid4().hex, name, arguments,
                                                     protocol_data={PROTOCOL: {"id": wire_id}}))
        if not tool_turn:
            output = [item for item in output if not formats.is_app_tool_call(item)]
        text_finished = (status == "completed" and not calls and not self._unmatched
                         and all(step.closed for step in self._steps.values() if step.kind in _STEP_KINDS)
                         and (not self._steps or any(item["type"] == "message" for item in output)))
        if tool_turn or text_finished:
            settled, reason = "completed", "tool_use" if tool_turn else "stop"
        elif status == "failed":
            settled, reason = "failed", "Google AI Ultra could not finish the response"
        elif status == "incomplete":
            settled, reason = "incomplete", "length"
        else:
            settled, reason = "incomplete", "Google AI Ultra did not finish a usable response"
        raw_usage = self._interaction.get("usage")
        usage = ({key: raw_usage[key] if type(raw_usage[key]) is int and raw_usage[key] >= 0 else None
                  for key in ["total_input_tokens", "total_output_tokens", "total_cached_tokens", "total_thought_tokens", "total_tokens"]
                  if key in raw_usage} if isinstance(raw_usage, dict) else None)
        return {"items": output, "status": settled, "stop_reason": reason, "usage": usage}


def decode_response(response):
    # The stream assembler is the only success decoder. A bare HTTP JSON
    # response cannot bypass its terminal-event and whole-tool-batch checks.
    status = response["status"]
    return formats.DecodedTurn(response["items"], {"protocol": PROTOCOL, "status": status,
                               "stop_reason": response["stop_reason"], "usage": response["usage"]},
                               complete=status == "completed")


def quota_rejection(status, text):
    """Use known Google rejection facts; never replay an ambiguous POST."""
    try:
        if any(text.startswith(prefix) for prefix in ["event:", "data:", ":"]):
            decoder = sse.SseDecoder()
            events = decoder.feed(text.encode("utf-8")) + decoder.finish()
            text = events[0].data if events else ""
        value = json.loads(text)
        value = value[0] if isinstance(value, list) and value else value
        details = value.get("error", value) if isinstance(value, dict) else {}
    except (ValueError, RecursionError):
        details = {}
    details = details if isinstance(details, dict) else {}
    message = details.get("message", "")
    message = message.lower() if isinstance(message, str) else ""
    entries = details.get("details")
    entries = [entry for entry in entries if isinstance(entry, dict)] if isinstance(entries, list) else []
    reasons = [entry.get("reason") for entry in entries if entry.get("@type") == "type.googleapis.com/google.rpc.ErrorInfo"]
    quotas = [violation for entry in entries if entry.get("@type") == "type.googleapis.com/google.rpc.QuotaFailure"
              and isinstance(entry.get("violations"), list) for violation in entry["violations"]
              if isinstance(violation, dict)]
    per_day = [quota for quota in quotas if "perday" in str(quota.get("quotaId", "")).lower()]
    if ((status == 400 and "not supported for per-user quota" in message)
            or (status == 429 and (any(str(quota.get("quotaValue")) == "0" for quota in per_day)
                                   or re.search(r"limit:\s*0 (?:tokens|requests) per day", message)))):
        return "model_not_on_plan", "This model is not available on the Google AI Ultra plan.", False
    if status == 429:
        if per_day or "reached today's" in message or re.search(r"\blimit:\s*\d+ (?:tokens|requests) per day\b", message):
            return "daily_limit", "The daily Google AI Ultra limit for this model has been reached.", False
        minute = (any("perminute" in str(quota.get("quotaId", "")).lower() for quota in quotas)
                  or bool(re.search(r"\blimit:\s*\d+ (?:tokens|requests) per minute\b", message)))
        return "rate_limit", "Google AI Ultra is limiting requests to this model.", minute
    if status == 403 and ("SERVICE_DISABLED" in reasons or "oauth client is not authorized" in message):
        return "app_not_approved", "Google has not authorized Loki to use AI Ultra.", False
    scope_denied = status == 403 and (
        "ACCESS_TOKEN_SCOPE_INSUFFICIENT" in reasons or "insufficient authentication scopes" in message)
    if status == 401 or scope_denied:
        return "sign_in_required", "Sign in again to use Google AI Ultra.", False
    if status == 402:
        return "no_eligible_plan", "This account does not have access to the Google AI Ultra plan.", False
    return "quota_request_rejected", "Google AI Ultra rejected the request.", False
