"""Transcript replay classification for ACP session/load.

The ACP front-end re-emits each historical transcript event as
``session/update`` notifications (user_message_chunk, agent_message_chunk,
tool-call updates) before answering ``session/load``.  This module is a
pure classifier: it maps each event to zero or more tuples:

* ("user", text)            -- user message text
* ("agent", text, key)      -- assistant text; key identifies the message
* ("tool", title, call_id)  -- a tool call, with its result if known

Events with no user-visible meaning (system instructions, provider-internal
reasoning) and unknown events are not assistant messages.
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


def classify_response(event: dict, *, show_reasoning=False):
    """Classify a `model_response` event into replay tuples."""
    blocks = []
    # Notices and response status belong to the live turn, not to the model.
    for item, thoughts in formats.response_display_items(event, show_reasoning=show_reasoning):
        blocks.extend(("thought", text, key) for key, kind, text in thoughts)
        if item.get("type") == "message":
            blocks.extend(classify_message(item))
        elif item.get("type") == "function_call":
            name = formats.tool_call_name(item) or "<unknown>"
            blocks.append(("tool", name, item.get("call_id")))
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
        if summary:
            return [("agent", summary.display_text, ("session_event", "context_replace"))]
    return []
