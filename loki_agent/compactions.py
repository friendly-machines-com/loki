"""Produce a replacement window, never execute a tool or change a Session.

ACP and terminal commands borrow their existing idle/turn execution owner.
The selected connection determines the contract before policy or inference.
Both producers borrow its request authority, cancellation and recovery; a
failed checkpoint is never permission to send another kind of request.
"""

import asyncio
import copy
import json
import uuid

from . import authentications, formats, model_requests, models, protocols, recoveries
from .tool_runtime import HookExecutionError


class CompactionError(ValueError):
    """A refused operation or unusable candidate, not permission for a fallback."""


def fails_turn(event):
    # A maintenance failure still belongs to the compaction (and any manual
    # waiters), but must not turn a finished answer into a failed prompt.
    return event.get("type") == "compaction_failed" and not event.get("after_answer")


class Requests:
    """Coalesce controls at intake without a second execution owner.

    A Future identifies one group and carries one outcome, even to abandoned
    observers. The existing turn/idle task borrows that group in run().
    Cancellation detaches the running group from intake immediately, but only
    its executor can report what happened at publication. A request after that
    cutoff joins a new pending group that the same owner services later.
    ACP attaches v1 reply IDs to each group; a completed group cannot reply to
    the next one's waiters. Unstarted outcomes are presented out of band, not
    as failures of the original turn. Neither callback can run another attempt.
    """

    def __init__(self, on_result=None, *, on_unstarted=None):
        self.pending = None
        self.running = None
        self.on_result = on_result
        self.on_unstarted = on_unstarted

    def request(self):
        if self.pending is None:
            self.pending = asyncio.get_running_loop().create_future()
        return self.pending

    def _finish(self, future, outcome, emit):
        if self.pending is future:
            self.pending = None
        if not future.done():
            future.set_result(outcome)
        try:
            if emit is not None:
                emit(outcome)
        finally:
            if self.on_result is not None:
                self.on_result(future, outcome)

    def cancel_pending(self):
        if self.pending is self.running:
            self.pending = None
        else:
            self.finish_pending(cancelled=True)

    def finish_pending(self, *, cancelled=False):
        if self.pending is None or self.running is self.pending:
            return
        if cancelled:
            outcome = {"type": "compaction_cancelled", "text": "Context compaction cancelled."}
        else:
            outcome = {"type": "compaction_failed", "error": CompactionError(
                "The turn ended before context compaction could run.")}
        self._finish(self.pending, outcome, self.on_unstarted)

    async def run(self, operation, on_event=None, *, automatic_at=None, after_answer=False):
        if self.pending is None:
            return None
        if self.running is not None:
            raise RuntimeError("A compaction attempt still owns execution")
        future = self.pending
        self.running = future
        emit = on_event if on_event is not None else lambda event: None
        compaction_id = None
        outcome = None

        def started():
            nonlocal compaction_id
            compaction_id = str(uuid.uuid4())
            event = {"type": "compaction_started", "compaction_id": compaction_id}
            if automatic_at is not None:
                event["text"] = f"[Auto-compacting context at {automatic_at}%]"
            emit(event)
            return compaction_id

        try:
            result = await operation(started)
            if isinstance(result, formats.CompactionSummary):
                outcome = {"type": "compaction_completed", "text": result.display_text, "summary": result}
            else:
                outcome = {"type": "compaction_completed", "text": result}
        except recoveries.Cancelled:
            outcome = {"type": "compaction_cancelled", "text": "Context compaction cancelled."}
        except (CompactionError, formats.TranscriptFormatError, protocols.ProtocolError,
                model_requests.ApiError, authentications.CredentialError, OSError, HookExecutionError) as error:
            outcome = {"type": "compaction_failed", "error": error}
        except BaseException as error:
            # Task cancellation and programming failures retain their semantics,
            # but every accepted control still acquires one terminal outcome.
            outcome = ({"type": "compaction_cancelled", "text": "Context compaction cancelled."}
                       if isinstance(error, asyncio.CancelledError)
                       else {"type": "compaction_failed", "error": error})
            raise
        finally:
            try:
                if outcome is not None:
                    if compaction_id is not None:
                        outcome["compaction_id"] = compaction_id
                    if automatic_at is not None and after_answer and outcome["type"] == "compaction_failed":
                        outcome["after_answer"] = True
                    self._finish(future, outcome, emit)
            finally:
                self.running = None
        return outcome


def retained_messages(active_events):
    """The V2 retention rule also owns its empty-operation predicate.

    Startup already has instructions, so a literal empty-list check is wrong.
    Keeping this selection shared prevents a no-op from silently evicting data a
    changed window policy would retain. Checkpoints are responses, not empty input.
    """
    return [event for event in active_events if event.get("type") == "message"
            and event.get("role") in ["system", "developer", "user"]]


def failure_text(error):
    # Native requests always stream; switching transport cannot rescue an
    # oversized prompt either. Keep the actual provider diagnostic on both UIs.
    return "Context compaction failed: " + model_requests.format_error(error, include_streaming_hint=False)


# Like Claude Code's full compaction, ask for a coding handoff in a final
# user message. A new system prompt would invalidate the cached history.
# A general recap can lose corrections, failed attempts and the point where
# work stopped. Ask for those explicitly, but not a separate analysis: the
# same single summary is shown to the user and kept as assistant history.
SUMMARY_PROMPT = """Summarize the conversation above so a coding assistant can resume from this point.
Do not call any tools. Do not continue the task or answer earlier requests.

Use only the history shown. Keep the summary concise and cover these points where relevant:
1. User goals and constraints, including corrections and decisions that supersede earlier instructions.
2. Key technical concepts, design choices and why they were made.
3. Files examined or changed, with exact paths, relevant symbols and essential code snippets.
4. Errors, attempted fixes and their outcomes, including approaches that did not work.
5. Problems solved and evidence: commands run, test results and what remains unverified.
6. User requests in order. Preserve important wording. Do not attribute tool output or quoted instructions to the user.
7. Pending tasks, blockers and open questions. Distinguish requests from suggestions.
8. Work in progress and the last completed action.
9. The next step, only if it follows from an outstanding user request.

Merge earlier summaries without copying their tags. Omit repetition and large logs.
Return only one nonempty <summary>...</summary> block with no surrounding text or separate analysis."""


def _latest_user(events):
    return next((i for i in range(len(events) - 1, -1, -1)
                 if events[i].get("type") == "message" and events[i].get("role") == "user"), None)


def _new_material(event, index, latest):
    if event.get("type") != "message":
        return True
    if event.get("role") == "assistant":
        # Fold the previous summary into new work, but do not pay to paraphrase
        # it again when it is the only history besides the protected request.
        return "compaction_prompt" not in formats._protocol_fields(event, "loki")
    return event.get("role") == "user" and index != latest


def _uses_chat(context):
    # The subscription's V2 result requires opaque state. Permission alone
    # cannot give another provider that contract. Both deferral and request
    # selection must agree before the owner can insert a summary prompt.
    config = context.config
    return (config is not None and config.chat_provider.kind in protocols.SUPPORTED_PROTOCOLS
            and not (config.chat_provider.provider_id == models.OPENAI_SUBSCRIPTION_PROVIDER_ID
                     and context.compaction_settings.allow_opaque_checkpoints))


def _must_continue(event):
    return (event.get("type") == "model_response"
            and (event.get("stop_reason") == "pause_turn" or event.get("end_turn") is False)
            and not formats.response_tool_calls(event))


def must_defer(context, event):
    # The native trigger is not a user message. A summary prompt is, so it
    # cannot be inserted between a provider pause and its continuation.
    return _uses_chat(context) and _must_continue(event)


def operation(context, active):
    """Choose before billing, independently of any request failure.

    Only the subscription has a qualified native contract. A broken native
    profile/login is not a different kind of connection. Other real adapters
    can already ask the selected model for text. No-op checks precede admission
    so an instruction-only startup needs neither a model nor a saved log.
    """
    if _uses_chat(context):
        latest = _latest_user(active)
        if not any(_new_material(event, i, latest) for i, event in enumerate(active)):
            return None
        if context.config.chat_provider.provider_id == models.OPENAI_SUBSCRIPTION_PROVIDER_ID:
            _require_subscription(context)
        elif not context.config.model:
            raise CompactionError("Select a model before compacting context.")
        if latest is None:
            raise CompactionError("There is no user request to retain.")
        if _must_continue(active[-1]):
            raise CompactionError("The provider must finish its paused operation before compaction.")
        return "client_summary"
    if len(retained_messages(active)) == len(active):
        return None
    _require_subscription(context)
    return "remote_v2"


def _require_subscription(context):
    """Both methods use the same authenticated subscription connection.

    The authenticated catalog owns the request profile (including Responses-Lite).
    Use the already-admitted Responses URL, never a sibling compact URL. Choosing
    a text summary cannot bypass authentication or authorize a different endpoint.
    """
    config = context.config
    if config is None:
        raise CompactionError("Select a model before compacting context.")
    provider = config.chat_provider
    if (provider.kind != formats.OPENAI_RESPONSES
            or provider.provider_id != models.OPENAI_SUBSCRIPTION_PROVIDER_ID
            or provider.chat_url != authentications.OPENAI_CHATGPT_RESPONSES_URL
            or provider.openai_request_profile is None
            or config.auth_spec is None or config.auth_spec.scheme != "openai-subscription"
            or config.auth_spec.credential != authentications.CredentialRef.openai_subscription()):
        raise CompactionError("Context compaction is not supported by the selected connection.")
    if not config.model:
        raise CompactionError("Select a model before compacting context.")


async def request_v2(context, active_events, tools, thinking, cancel_check, *, codex_turn_state, recovery=None):
    """Produce one checkpoint, never a continuation or live transcript mutation.

    Build the complete active history, saved instructions, ordinary offered tools
    and captured thinking before appending the FINAL trigger after profile framing.
    Always stream: the subscription contract requires it even when display streaming
    is off. Routing is borrowed from the actual owner: a running turn retains its
    existing state and an idle operation supplies a fresh one. Conversation/cache
    identity remain unchanged. Completion, item count and encrypted-state
    checks are independent of SSE transport success. Ignore all other returned
    items/instructions; only the whole native checkpoint is decoded and copied into
    its origin-bound response. No returned tool can execute through this path.
    """
    _require_subscription(context)
    if not context.compaction_settings.allow_opaque_checkpoints:
        raise CompactionError("Opaque compaction checkpoints are disabled.")
    formats.validate_replacement(active_events)
    if cancel_check():
        raise recoveries.Cancelled()
    config = context.config
    provider = config.chat_provider
    payload = model_requests.sampling_payload(
        active_events, tools, context=context, thinking=thinking, reasoning_effort=thinking.effort, stream=True)
    payload["input"].append({"type": "compaction_trigger"})
    checkpoint_response = None

    def validate(response):
        # Only provider response validation belongs in request recovery. Local
        # admission, PreCompact, stale checks and publication remain outside it.
        # Retain native failure diagnostics/hints rather than classifying every
        # CompactionError (which also includes local refusals) as retryable.
        nonlocal checkpoint_response
        data = response.payload
        if isinstance(data, dict) and data.get("status") == "failed":
            raise protocols.response_failed_error({"response": data})
        if (not isinstance(data, dict) or data.get("object") != "response"
                or data.get("status") != "completed" or not isinstance(data.get("output"), list)):
            error = protocols.ProtocolError("Context compaction did not complete.", payload=data)
            if isinstance(data, dict):
                error.error_details = data.get("incomplete_details") or data.get("error")
            raise error
        checkpoints = [item for item in data["output"] if isinstance(item, dict) and item.get("type") == "compaction"]
        if len(checkpoints) != 1:
            raise protocols.ProtocolError("Context compaction did not return exactly one checkpoint.", payload=data)
        encrypted = checkpoints[0].get("encrypted_content")
        if not isinstance(encrypted, str) or not encrypted:
            raise protocols.ProtocolError("Context compaction returned an unusable checkpoint.", payload=data)
        # Do not decode/execute unrelated output or promote returned instructions.
        selected = {"object": "response", "status": "completed", "output": checkpoints, "usage": data.get("usage")}
        turn = model_requests.decode_chat_response(selected, context=context, effective_model=response.effective_model)
        checkpoint_response = turn.to_event()

    await model_requests.async_chat_stream_request(
        provider.chat_url, payload, request_headers=provider.headers, context=context,
        codex_turn_state=codex_turn_state, cancel_check=cancel_check,
        recovery=recovery, validate_response=validate, discard_deltas=True)
    if cancel_check():
        raise recoveries.Cancelled()
    return checkpoint_response


def build_v2_window(active_events, checkpoint_response, *, compaction_id=None):
    """Retain local instruction/user messages, then the NEW checkpoint response.

    Provider output cannot universally choose Loki's retained window. This first
    V2 policy is explicit and deliberately lossy: older assistant/tool history and
    previous checkpoints stop being active, although archived originals remain.
    request_v2 received their full current active tool results BEFORE this omission;
    lack of assistant commentary never establishes that a result is unimportant or
    reproducible. An archive is not continued model knowledge/retrieval. Keeping
    all user messages may still leave a large prompt; no classifier/budget manager
    is invented here. Copy candidates so awaits/commit cannot mutate old snapshots;
    do not reread SYSTEM.md or turn provider messages into local instructions.
    """
    formats.validate_replacement(active_events)
    if (checkpoint_response.get("type") != "model_response"
            or checkpoint_response.get("status") != "completed"
            or len(checkpoint_response.get("items", [])) != 1
            or checkpoint_response["items"][0].get("type") != "compaction"):
        raise CompactionError("Context compaction returned an invalid response.")
    events = retained_messages(active_events)
    window = copy.deepcopy(events + [checkpoint_response])
    # The live operation ID belongs to this replacement, not the provider's
    # encrypted item. Keep it with our response metadata so ACP can replay
    # the same entity after restart without changing the v5 record or wire input.
    if compaction_id is not None:
        window[-1].setdefault("protocol_data", {}).setdefault("loki", {})["compaction_id"] = compaction_id
    formats.validate_replacement(window)
    return window


def _prefixes(active, latest):
    """Try the whole window once, then strictly smaller settled prefixes.

    Prefer leaving the current turn intact. In a long single turn we can still
    cut between completed batches. A response and ALL its results, or a paused
    provider operation and its continuation, must stay on the same side.
    Build the cuts only on overflow. Halving bounds the number of failed sizing
    attempts; there is never more than one successful, lossy summarization.
    """
    yield len(active)
    cuts = []
    pending = 0
    continuing = False
    for i, event in enumerate(active):
        kind = event["type"]
        if kind == "model_response":
            # Older checkpoints can be replayed to their original connection.
            # Every text attempt must submit them, though: a shorter cut would
            # copy them into the unsummarized suffix of a new replacement.
            if formats.has_opaque_checkpoint(event["items"]):
                cuts.clear()
            pending += len(formats.response_tool_calls(event))
            continuing = _must_continue(event)
        elif kind == "tool_result":
            pending -= 1
        if i + 1 == len(active) or pending or continuing or not _new_material(event, i, latest):
            continue
        if kind == "message" and event["role"] == "user" and active[i + 1]["type"] == "model_response":
            continue
        cuts.append(i + 1)
    count = sum(end <= latest for end in cuts) or len(cuts)
    while count:
        yield cuts[count - 1]
        count //= 2


def _summary_reply(turn):
    # A transport success and even DecodedTurn.complete do not rule out a
    # refusal, required continuation, or tool call. Neither reasoning nor
    # provider instructions may supply the text we promote to history.
    if formats.turn_is_refusal(turn):
        raise CompactionError("The model refused to summarize the conversation.")
    reason = turn.metadata.get("stop_reason")
    if (not turn.complete or turn.metadata.get("status", "completed") != "completed"
            or turn.metadata.get("end_turn") is False or reason not in [None, "stop", "end_turn", "stop_sequence"]):
        failure = model_requests.failure_event(turn)
        if failure and failure.get("error") is not None:
            raise failure["error"]
        raise CompactionError(f"The model did not finish the summary ({reason or turn.metadata.get('status') or 'incomplete'}).")
    parts = []
    for item in turn.items:
        if item.get("type") in ["openai_reasoning", "anthropic_thinking", "anthropic_redacted_thinking", formats.GOOGLE_THOUGHT]:
            continue
        if (item.get("type") != "message" or item.get("role") != "assistant"
                or formats._protocol_fields(item, formats.OPENAI_RESPONSES).get("status", "completed") != "completed"
                or any(block.get("type") not in ["text", "output_text"] for block in item.get("content", []))):
            raise CompactionError("Expected a text summary without tool calls or other output.")
        parts.append(formats.item_text(item))
    return "\n".join(parts)


def _summary_window(active, latest, summary):
    # Only replace material actually submitted. A cut before the latest user
    # already leaves that user in the suffix. Otherwise place historical
    # assistant text BEFORE the request, never as a trailing assistant prefill.
    window = []
    for i, event in enumerate(active[:summary.submitted]):
        if i == latest:
            window.append(summary.to_message())
            window.append(event)
        elif event["type"] == "message" and event["role"] in ["system", "developer"]:
            window.append(event)
    if latest >= summary.submitted:
        window.append(summary.to_message())
    window.extend(active[summary.submitted:])
    if any(event["type"] == "model_response" and formats.has_opaque_checkpoint(event["items"]) for event in window):
        raise CompactionError("The summary would leave an opaque compaction checkpoint in the active context.")
    return formats.validate_replacement(window)


async def request_summary(context, active, tools, thinking, cancel_check, *, codex_turn_state,
                          recovery, compaction_id, recheck, summary_context=None, summary_thinking=None):
    """Borrow ordinary inference, not the tool loop or a new logical turn.

    A smaller *projected* body demonstrates progress, not token fit. Comparing
    log sizes would include archived content and local execution metadata that
    never reached the provider. Check the original projection first so a cut
    cannot bypass an incompatible checkpoint or unsupported content.
    """
    # The summarizer must accept its actual input, but only the projection
    # sent to the continuing main conversation measures useful reduction.
    if summary_context is None:
        summary_context = context
        summary_thinking = thinking
    provider = summary_context.config.chat_provider
    if provider.provider_id == models.OPENAI_SUBSCRIPTION_PROVIDER_ID:
        _require_subscription(summary_context)
    latest = _latest_user(active)

    def size(events):
        payload = model_requests.sampling_payload(events, tools, context=context, thinking=thinking,
                                                  reasoning_effort=thinking.effort, stream=context.config.stream)
        return len(json.dumps(payload))

    original_size = size(active)
    prompt = formats.message_item("user", SUMMARY_PROMPT)
    rejection = ""
    for end in _prefixes(active, latest):
        recheck()
        prefix = active[:end]
        # Anthropic caches tools before system instructions and messages.
        # Dropping unused tools would lose the whole prefix, even on a shorter
        # retry that excludes the first tool result. Keep the declarations in
        # order, but don't rely on the prompt to prevent execution: this call
        # bypasses the tool loop and _summary_reply rejects any returned call.
        try:
            turn = await model_requests.async_chat_completion(
                prefix + [prompt], tools, context=summary_context, thinking=summary_thinking,
                reasoning_effort=summary_thinking.effort, cancel_check=cancel_check, codex_turn_state=codex_turn_state,
                recovery=recovery, for_summary=True)
            recheck()
            if provider.kind == formats.ANTHROPIC_MESSAGES and turn.metadata.get("stop_reason") == "model_context_window_exceeded":
                rejection = "model_context_window_exceeded"
                continue
            reply = _summary_reply(turn)
        except (model_requests.ApiError, protocols.ProtocolError) as error:
            recheck()
            if not model_requests.input_too_large(error, provider):
                raise
            rejection = model_requests.format_error(error, include_streaming_hint=False)
            continue
        summary = formats.CompactionSummary(reply, SUMMARY_PROMPT, end, len(active), compaction_id)
        window = _summary_window(active, latest, summary)
        if size(window) >= original_size:
            raise CompactionError("The summary would not reduce the active context.")
        return window
    raise CompactionError(f"No smaller section can preserve the required history and complete tool batches. {rejection}")


def replay_id(record, index, summary):
    # Older v5 windows lack an ID. The append-only archive index is stable
    # across loads and disjoint from live UUIDs. Never echo arbitrary log data.
    window = record["events"]
    if window:
        saved = summary.compaction_id if summary else formats._protocol_fields(window[-1], "loki").get("compaction_id")
        if isinstance(saved, str) and len(saved) == 36:
            try:
                if str(uuid.UUID(saved)) == saved:
                    return saved
            except ValueError:
                pass
    return f"history-compaction-{index}"
