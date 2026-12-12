"""Transcript replay classification for ACP session/load.

The ACP front-end re-emits each historical transcript event as
``session/update`` notifications (user_message_chunk, agent_message_chunk,
tool-call updates) before answering ``session/load``.  This module is a
pure classifier: it maps each event to zero or more tuples:

* ("user", text)            -- user message text
* ("agent", text, key)      -- assistant text; key identifies the message
* ("tool", title, call_id)  -- a tool call, with its result if known

Events with no user-visible meaning (system instructions, provider-internal
reasoning) classify to nothing.  Unknown event types become agent text,
never dropped.
"""

from __future__ import annotations

from . import formats, process_outputs


def _message_text(item: dict) -> str:
    return formats.item_text(item).strip()


def classify_message(item: dict):
    """Classify a transcript `message` event.

    Returns a list of tuples; empty for system/developer messages.
    """
    role = item.get("role")
    if role in ["system", "developer"]:
        return []
    text = _message_text(item)
    if not text and not any(
            isinstance(c, dict) and c.get("type") in process_outputs.MEDIA_PLACEHOLDERS
            for c in item.get("content", [])):
        return []
    blocks = []
    if text:
        blocks.append(("user" if role == "user" else "agent", text,
                       ("message", role)))
    for content in item.get("content", []):
        if not isinstance(content, dict):
            continue
        label = process_outputs.MEDIA_PLACEHOLDERS.get(content.get("type"))
        if label is not None:
            blocks.append(("agent" if role != "user" else "user", label,
                           ("message", role)))
    return blocks


def classify_response_item(item: dict, response: dict, *, show_reasoning=False):
    """Classify one item inside a `model_response` event."""
    item_type = item.get("type")
    thoughts = ([('thought', text, key)
                 for key, kind, text in formats.reasoning_segments(
                     [item], source=formats.reasoning_field(response))]
                if show_reasoning else [])
    if item_type == "message":
        return thoughts + classify_message(item)
    if item_type == "function_call":
        name = formats.tool_call_name(item) or "<unknown>"
        return [("tool", name, item.get("call_id"))]
    # Opaque continuation data is never part of the readable projection.
    return thoughts


def classify_response(event: dict, *, show_reasoning=False):
    """Classify a `model_response` event into replay tuples."""
    blocks = []
    # Provider notices are persisted for terminal replay but ACP has no
    # metadata update for them. Do not fabricate assistant speech.
    status = event.get("status", "completed")
    if status != "completed":
        blocks.append((
            "agent", f"[Model response {status}]",
            ("response", event.get("model") or "")))
    for item in event.get("items", []):
        blocks.extend(classify_response_item(item, event, show_reasoning=show_reasoning))
    return blocks


def classify_tool_result(item: dict):
    """Classify a top-level `tool_result` event."""
    name = item.get("name") or item.get("call_id") or "<unknown>"
    label = "Tool error" if item.get("is_error") else "Tool result"
    text = process_outputs.presentation_text(item.get("content", [])).strip()
    # ACP history shows only the first line. A failed result alone would
    # not warn that an interrupted command might already have taken effect.
    if item.get("is_error") and (item.get("execution") or {}).get("status") == "interrupted":
        return [("tool", f"{name}: {text}", item.get("call_id"))]
    return [("tool", f"{label}: {name}" + (f"\n{text}" if text else ""),
             item.get("call_id"))]


def classify_event(event: dict, *, show_reasoning=False):
    """Classify one canonical transcript event into replay tuples."""
    event_type = event.get("type")
    if event_type == "message":
        return classify_message(event)
    if event_type == "model_response":
        return classify_response(event, show_reasoning=show_reasoning)
    if event_type == "tool_result":
        return classify_tool_result(event)
    if event_type == "context_replace":
        # V1 without typed compactions sees the same labeled command output
        # as live delivery. Never recurse into retained messages/checkpoints.
        summary = formats.CompactionSummary.from_window(event["events"])
        text = summary.display_text if summary else "[Context compacted]"
        return [("agent", text, ("session_event", "context_replace"))]
    # Unknown event types become visible text rather than being dropped.
    from pprint import pformat
    return [("agent",
             f"[Session event: {event_type or 'unknown'}]\n"
             f"{pformat(event, width=100)}",
             ("session_event", str(event_type)))]
