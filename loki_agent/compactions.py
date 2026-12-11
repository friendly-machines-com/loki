"""Native checkpoint requests and explicit retained-window policy, not Session I/O.

Terminal and ACP explicit requests borrow their existing idle/turn execution
owner. An ordinary tool-loop response would execute calls and create task history;
a V2 request must only produce a validated candidate. Borrow an explicit RequestContext and
its existing credential leases, exact-URL authorization, cancellation and
prepared-request replay. Active turns lend their same recovery policy; idle
operations retain bounded transport retries. There is no second client/retry controller,
ambient credential lookup, summary fallback, endpoint or profile switch here.
"""

import asyncio
import copy
import uuid

from . import authentications, formats, model_requests, protocols, recoveries
from .tool_runtime import HookExecutionError


class CompactionError(ValueError):
    """A refused operation or unusable candidate, not permission for a fallback."""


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

    async def run(self, operation, on_event=None):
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
            emit({"type": "compaction_started", "compaction_id": compaction_id})
            return compaction_id

        try:
            text = await operation(started)
            outcome = {"type": "compaction_completed", "text": text}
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
    # Both frontends label the same failure. This request always streams, so
    # select the shared diagnostic without the inapplicable opt-out advice.
    return "Context compaction failed: " + model_requests.format_error(error, include_streaming_hint=False)


def require_v2(context):
    """Admit the native subscription contract, not a model-name capability guess.

    The authenticated catalog owns the request profile (including Responses-Lite).
    The tested contract uses the already-admitted Responses URL, never a sibling
    compact URL. This admits an operation, not universal model/deployment support:
    a provider/context-limit rejection is reported without trimming or fallback.
    """
    config = context.config
    if config is None:
        raise CompactionError("Select a model before compacting context.")
    provider = config.chat_provider
    if (provider.kind != formats.OPENAI_RESPONSES
            or provider.provider_id != "openai-subscription"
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
    require_v2(context)
    formats.validate_replacement(active_events)
    if cancel_check():
        raise recoveries.Cancelled()
    config = context.config
    provider = config.chat_provider
    payload = provider.streaming_chat_payload(
        active_events, tools, config.model, prompt_cache_key=context.conversation_id,
        reasoning_effort=thinking.effort, thinking_mode=thinking.mode,
        thinking_budget=thinking.budget, reasoning_retention=thinking.retention,
        reasoning_traces=thinking.traces)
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


def replay_id(record, index):
    # Older v5 windows lack an ID. The append-only archive index is stable
    # across loads and disjoint from live UUIDs. Never echo arbitrary log data.
    window = record["events"]
    if window:
        saved = formats._protocol_fields(window[-1], "loki").get("compaction_id")
        if isinstance(saved, str) and len(saved) == 36:
            try:
                if str(uuid.UUID(saved)) == saved:
                    return saved
            except ValueError:
                pass
    return f"history-compaction-{index}"
