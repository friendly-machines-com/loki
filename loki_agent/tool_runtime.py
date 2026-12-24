import asyncio
import contextlib
import copy
import inspect
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from . import diagnostics, host_process, process_outputs, recoveries
from .lifetimes import finish_cleanup
from .settings import HookSettings


class ToolSchemaError(ValueError):
    pass


class HookExecutionError(RuntimeError):
    pass


SCHEMA_ANNOTATION_KEYS = {"description", "default", "format"}
SCHEMA_VALIDATION_KEYS = {
    "type", "properties", "required", "additionalProperties", "enum", "items",
    "minLength", "maxLength", "minimum", "maximum", "minItems", "maxItems",
}
SCHEMA_ALLOWED_KEYS = SCHEMA_ANNOTATION_KEYS | SCHEMA_VALIDATION_KEYS

_UNSET = object()


def format_path(path) -> str:
    result = "$"
    for key in path:
        if isinstance(key, int):
            result += f"[{key}]"
        else:
            result += f".{key}"
    return result


def json_type_name(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def matches_json_type(value, expected_type: str) -> bool:
    if expected_type == "null":
        return value is None
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    raise ToolSchemaError(f"unsupported type {expected_type!r}")


def _expected_types(schema, path):
    if "type" not in schema:
        return []
    expected = schema["type"]
    if isinstance(expected, str):
        result = [expected]
    elif (isinstance(expected, list)
          and all(isinstance(item, str) for item in expected)):
        result = list(expected)
    else:
        raise ToolSchemaError(
            f"{format_path(path)}: type must be a string or list of strings")
    for expected_type in result:
        matches_json_type(None, expected_type)
    return result


@dataclass(frozen=True)
class ValidationIssue:
    path: list
    code: str
    message: str
    expected: object = None
    actual_type: str | None = None

    def to_dict(self):
        result = {
            "path": list(self.path),
            "display_path": format_path(self.path),
            "code": self.code,
            "message": self.message,
        }
        if self.expected is not None:
            result["expected"] = copy.deepcopy(self.expected)
        if self.actual_type is not None:
            result["actual_type"] = self.actual_type
        return result


def validate_schema(schema: dict, value, path=()) -> list[ValidationIssue]:
    if not isinstance(schema, dict):
        raise ToolSchemaError(
            f"{format_path(path)}: schema must be an object")
    unsupported = sorted(set(schema) - SCHEMA_ALLOWED_KEYS)
    if unsupported:
        raise ToolSchemaError(
            f"{format_path(path)}: unsupported schema keys: "
            + ", ".join(unsupported))

    expected_types = _expected_types(schema, path)
    if (expected_types
            and not any(matches_json_type(value, expected_type)
                        for expected_type in expected_types)):
        expected_label = " or ".join(expected_types)
        actual_type = json_type_name(value)
        return [ValidationIssue(
            list(path),
            "type",
            f"{format_path(path)} must be {expected_label}, "
            f"got {actual_type}",
            expected=expected_types,
            actual_type=actual_type,
        )]

    issues = []
    if "enum" in schema and value not in schema["enum"]:
        allowed = ", ".join(repr(item) for item in schema["enum"])
        issues.append(ValidationIssue(
            list(path),
            "enum",
            f"{format_path(path)} must be one of: {allowed}",
            expected=copy.deepcopy(schema["enum"]),
            actual_type=json_type_name(value),
        ))

    if isinstance(value, dict):
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            raise ToolSchemaError(
                f"{format_path(path)}: properties must be an object")
        required = schema.get("required", [])
        if (not isinstance(required, list)
                or not all(isinstance(item, str) for item in required)):
            raise ToolSchemaError(
                f"{format_path(path)}: required must be a list of strings")
        for key in required:
            if key not in value:
                child_path = list(path) + [key]
                issues.append(ValidationIssue(
                    child_path,
                    "required",
                    f"{format_path(child_path)} is required",
                    expected="present",
                    actual_type="missing",
                ))
        additional = schema.get("additionalProperties", True)
        if additional is False:
            for key in sorted(set(value) - set(properties)):
                child_path = list(path) + [key]
                issues.append(ValidationIssue(
                    child_path,
                    "additional_property",
                    f"{format_path(child_path)} is not allowed",
                    expected="absent",
                    actual_type=json_type_name(value[key]),
                ))
        elif additional is not True:
            raise ToolSchemaError(
                f"{format_path(path)}: additionalProperties must be "
                "true or false")
        for key, subschema in properties.items():
            if key in value:
                issues.extend(validate_schema(
                    subschema, value[key], list(path) + [key]))

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            issues.append(ValidationIssue(
                list(path),
                "min_items",
                f"{format_path(path)} must contain at least "
                f"{schema['minItems']} items",
                expected=schema["minItems"],
                actual_type="array",
            ))
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            issues.append(ValidationIssue(
                list(path),
                "max_items",
                f"{format_path(path)} must contain at most "
                f"{schema['maxItems']} items",
                expected=schema["maxItems"],
                actual_type="array",
            ))
        if "items" in schema:
            for index, item in enumerate(value):
                issues.extend(validate_schema(
                    schema["items"], item, list(path) + [index]))

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            issues.append(ValidationIssue(
                list(path),
                "min_length",
                f"{format_path(path)} must be at least "
                f"{schema['minLength']} characters",
                expected=schema["minLength"],
                actual_type="string",
            ))
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            issues.append(ValidationIssue(
                list(path),
                "max_length",
                f"{format_path(path)} must be at most "
                f"{schema['maxLength']} characters",
                expected=schema["maxLength"],
                actual_type="string",
            ))

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            issues.append(ValidationIssue(
                list(path),
                "minimum",
                f"{format_path(path)} must be >= {schema['minimum']}",
                expected=schema["minimum"],
                actual_type=json_type_name(value),
            ))
        if "maximum" in schema and value > schema["maximum"]:
            issues.append(ValidationIssue(
                list(path),
                "maximum",
                f"{format_path(path)} must be <= {schema['maximum']}",
                expected=schema["maximum"],
                actual_type=json_type_name(value),
            ))
    return issues


def _value_at(value, path):
    current = value
    for key in path:
        current = current[key]
    return current


def _schema_at(schema, path):
    current = schema
    for key in path:
        if isinstance(key, int):
            current = current.get("items", {})
        else:
            current = current.get("properties", {}).get(key, {})
    return current


def _parent_schema_at(schema, path):
    return _schema_at(schema, path[:-1])


def _replace_at(value, path, replacement):
    if not path:
        return copy.deepcopy(replacement)
    parent = _value_at(value, path[:-1])
    parent[path[-1]] = copy.deepcopy(replacement)
    return value


def _remove_at(value, path):
    if not path:
        raise ValueError("cannot remove the root tool input")
    parent = _value_at(value, path[:-1])
    del parent[path[-1]]


@dataclass
class ToolAdjustment:
    hook: str
    rule: str
    path: list
    operation: str
    value: object = None

    def to_dict(self):
        result = {
            "hook": self.hook,
            "rule": self.rule,
            "path": list(self.path),
            "display_path": format_path(self.path),
            "operation": self.operation,
        }
        # The operation owns value presence; None is a valid JSON replacement.
        if self.operation in ["add", "replace"]:
            result["value"] = copy.deepcopy(self.value)
        return result


@dataclass
class RepairResult:
    value: object
    issues: list[ValidationIssue]
    adjustments: list[ToolAdjustment]


def _array_item_accepts(schema, value):
    item_schema = schema.get("items")
    return item_schema is None or not validate_schema(item_schema, value)


def repair_tool_input(schema, value, hook_id="loki.input-repair") -> RepairResult:
    effective = copy.deepcopy(value)
    adjustments = []
    issues = validate_schema(schema, effective)
    if not issues:
        return RepairResult(effective, [], [])

    for _pass in range(8):
        changed = False
        for issue in list(issues):
            try:
                current = _value_at(effective, issue.path)
            except (KeyError, IndexError, TypeError):
                continue
            field_schema = _schema_at(schema, issue.path)
            if issue.code != "type":
                continue
            expected_types = _expected_types(field_schema, issue.path)
            if current is None and issue.path:
                parent_schema = _parent_schema_at(schema, issue.path)
                required = parent_schema.get("required", [])
                if (isinstance(issue.path[-1], str)
                        and issue.path[-1] not in required
                        and "null" not in expected_types):
                    _remove_at(effective, issue.path)
                    adjustments.append(ToolAdjustment(
                        hook_id,
                        "optional_null_omission",
                        issue.path,
                        "remove",
                    ))
                    changed = True
                continue
            if "array" not in expected_types:
                continue
            replacement = _UNSET
            rule = None
            if isinstance(current, str):
                try:
                    parsed = json.loads(current)
                except json.JSONDecodeError:
                    parsed = _UNSET
                if isinstance(parsed, list):
                    replacement = parsed
                    rule = "json_encoded_array"
                elif _array_item_accepts(field_schema, current):
                    replacement = [current]
                    rule = "bare_string_array"
            elif current == {}:
                replacement = []
                rule = "empty_object_array"
            if replacement is not _UNSET:
                effective = _replace_at(
                    effective, issue.path, replacement)
                adjustments.append(ToolAdjustment(
                    hook_id,
                    rule,
                    issue.path,
                    "replace",
                    replacement,
                ))
                changed = True
        new_issues = validate_schema(schema, effective)
        if not new_issues:
            return RepairResult(effective, [], adjustments)
        if not changed:
            return RepairResult(effective, new_issues, adjustments)
        issues = new_issues
    return RepairResult(effective, issues, adjustments)


def diff_values(before, after, hook_id, path=()):
    if type(before) is not type(after):
        return [ToolAdjustment(
            hook_id, "custom_hook", list(path), "replace", after)]
    if isinstance(before, dict):
        changes = []
        for key in sorted(set(before) - set(after)):
            changes.append(ToolAdjustment(
                hook_id, "custom_hook", list(path) + [key], "remove"))
        for key in sorted(set(after) - set(before)):
            changes.append(ToolAdjustment(
                hook_id, "custom_hook", list(path) + [key],
                "add", after[key]))
        for key in sorted(set(before) & set(after)):
            changes.extend(diff_values(
                before[key], after[key], hook_id, list(path) + [key]))
        return changes
    if isinstance(before, list):
        if before == after:
            return []
        return [ToolAdjustment(
            hook_id, "custom_hook", list(path), "replace", after)]
    if before != after:
        return [ToolAdjustment(
            hook_id, "custom_hook", list(path), "replace", after)]
    return []


@dataclass
class HookRecord:
    hook: str
    phase: str
    status: str
    message: str | None = None

    def to_dict(self):
        result = {
            "hook": self.hook,
            "phase": self.phase,
            "status": self.status,
        }
        if self.message:
            result["message"] = self.message
        return result


@dataclass
class ToolInvocation:
    call_id: str | None
    tool_name: str
    raw_arguments: object
    original_arguments: object
    effective_arguments: object
    schema: dict
    cwd: str | None = None
    model: str | None = None
    provider: str | None = None
    parse_error: str | None = None
    validation_issues: list[ValidationIssue] = field(default_factory=list)
    adjustments: list[ToolAdjustment] = field(default_factory=list)
    hook_records: list[HookRecord] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    denied_reason: str | None = None
    denied_by: str | None = None
    changed_paths: list[str] = field(default_factory=list)
    invalidate_all_files: bool = False
    # Remote tools have no reviewed built-in repair semantics. Hooks may
    # still make explicit changes, all checked against the same contract.
    repair_builtin: bool = field(default=True, kw_only=True)

    def interrupted_hook(self, registered, phase):
        # A stopped hook can have written files without returning changed_paths.
        # Its missing reply cannot certify any earlier observation as current.
        self.invalidate_all_files = True
        self.hook_records.append(HookRecord(registered.hook_id, phase, 'cancelled'))

    def to_hook_dict(self):
        return {
            "call_id": self.call_id,
            "tool_name": self.tool_name,
            "raw_arguments": copy.deepcopy(self.raw_arguments),
            "original_arguments": copy.deepcopy(self.original_arguments),
            "effective_arguments": copy.deepcopy(self.effective_arguments),
            "schema": copy.deepcopy(self.schema),
            "cwd": self.cwd,
            "model": self.model,
            "provider": self.provider,
            "parse_error": self.parse_error,
            "validation_issues": [
                issue.to_dict() for issue in self.validation_issues],
            "adjustments": [
                adjustment.to_dict()
                for adjustment in self.adjustments
            ],
        }


@dataclass
class PreHookDecision:
    action: str = "continue"
    arguments: object = _UNSET
    message: str | None = None
    note: str | None = None
    changed_paths: list[str] = field(default_factory=list)
    invalidate_all_files: bool = False


@dataclass
class PostHookDecision:
    note: str | None = None
    changed_paths: list[str] = field(default_factory=list)
    invalidate_all_files: bool = False


@dataclass
class ToolOutcome:
    # Hooks and saved execution records need the same facts. A handler error
    # differs from rejection even when the two have identical diagnostic text.
    status: Literal['rejected', 'invalid', 'success', 'tool_error']
    content: str | list[dict]
    process_output: dict | None = None

    @property
    def executed(self):
        return self.status in ['success', 'tool_error']

    @property
    def ok(self):
        return self.status == 'success'

    def to_hook_dict(self):
        return {
            "status": self.status,
            "executed": self.executed,
            "ok": self.ok,
            "content": self.content,
        }


@dataclass
class RegisteredHook:
    hook_id: str
    callback: Callable[..., Any]
    on_error: str
    matcher: Callable[..., Any] | None = None


async def _call_hook(callback, *args, cancel_event):
    # Race once, at the outermost hook boundary. Ordinary hooks can suspend
    # outside the command runner, whereas recovery and compaction call the
    # runner directly. Join the loser: the creator owns unpublished rollback
    # and exchange owns the returned process through retirement.
    async def invoke():
        if cancel_event is not None and cancel_event.is_set():
            raise recoveries.Cancelled()
        result = callback(*args)
        if inspect.isawaitable(result):
            return await result
        return result

    if cancel_event is None:
        return await invoke()
    operation = asyncio.create_task(invoke())
    cancel_task = None
    try:
        cancel_task = asyncio.create_task(cancel_event.wait())
        await asyncio.wait([operation, cancel_task], return_when=asyncio.FIRST_COMPLETED)
        if cancel_event.is_set():
            raise recoveries.Cancelled()
        return operation.result()
    finally:
        tasks = [task for task in [operation, cancel_task] if task is not None]
        for task in tasks:
            if not task.done():
                task.cancel()
        await finish_cleanup(asyncio.gather(*tasks, return_exceptions=True))


class ToolHookPipeline:
    def __init__(self):
        self.pre_hooks = []
        self.gate_hooks = []
        self.post_hooks = []
        self.turn_end_hooks = []
        # Settings supplies validated policy commands; recover_turn
        # consumes the first explicit decision. make_turn_recovery captures this
        # pipeline once for terminal/ACP; request replay and history continuation
        # share that object's accounting, not another counter in this list.
        # Final observers stay in turn_end_hooks and cannot authorize inference.
        self.turn_error_hooks = []
        self.pre_compact_hooks = []
        self.post_compact_hooks = []

    def add_pre(self, hook_id, callback, on_error="deny", matcher=None):
        self.pre_hooks.append(RegisteredHook(
            hook_id, callback, on_error, matcher))

    def add_gate(self, hook_id, callback, on_error="deny", matcher=None):
        self.gate_hooks.append(RegisteredHook(
            hook_id, callback, on_error, matcher))

    def add_post(self, hook_id, callback, on_error="continue", matcher=None):
        self.post_hooks.append(RegisteredHook(
            hook_id, callback, on_error, matcher))

    @property
    def has_custom_hooks(self):
        return bool(self.pre_hooks or self.gate_hooks or self.post_hooks
                    or self.turn_end_hooks or self.turn_error_hooks
                    or self.pre_compact_hooks or self.post_compact_hooks)

    async def prepare_compaction(self, payload, *, cancel_event, file_observations):
        """Run PreCompact policy once per target, OUTSIDE transport retries.

        loki.compact_context_async supplies saved-log identity/path, not credentials.
        That path can reveal sensitive archived history to trusted user-configured
        commands. Pre-tool transformations and turn-error retry decisions are not
        context producers either; this gate only allows/denies, never accepts events,
        replacements or instructions. Empty successful output follows the runner's
        existing continue convention; malformed output/process failure denies.
        """
        for hook in self.pre_compact_hooks:
            result = await hook.compaction_response(payload, cancel_event, file_observations)
            if set(result) - {"action", "message", "changed_paths"}:
                raise HookExecutionError("PreCompact accepts only an allow/deny decision and file-effect bookkeeping")
            action = result.get("action", "continue")
            message = result.get("message")
            if action not in ["continue", "deny"] or (message is not None and not isinstance(message, str)):
                raise HookExecutionError("PreCompact returned an invalid allow/deny decision")
            if action == "deny":
                raise HookExecutionError(message or "Context compaction was denied by a configured hook.")

    async def finish_compaction(self, payload, *, cancel_event, file_observations, recheck, report):
        """Check the validated result before compact_context_async publishes it.

        PreCompact cannot inspect the new summary; a check after saving is too
        late to reject it. Return only notices for the caller to show on success,
        never content for the model. Recheck before each command and on failure:
        a hook's error policy cannot override cancellation or a stale result.
        """
        notices = []
        for hook in self.post_compact_hooks:
            recheck()
            try:
                result = await hook.compaction_response(payload, cancel_event, file_observations)
                if set(result) - {"message", "changed_paths"}:
                    raise HookExecutionError("post_compact accepts only message and changed_paths")
                message = result.get("message", "")
                if not isinstance(message, str):
                    raise HookExecutionError("message must be a string")
                if message:
                    message.encode("utf-8")
                    notices.append((hook.config.hook_id, message))
            except recoveries.Cancelled:
                raise
            except Exception as error:
                recheck()
                title = f"Post-compaction hook {hook.config.hook_id!r} failed:"
                detail = diagnostics.exception_text(error)
                if hook.config.on_error == "deny":
                    raise HookExecutionError(f"{title} {detail}") from error
                report(title, detail, severity="warning")
        return notices

    async def recover_turn(self, payload, *, cancel_event):
        """Run policy in config order; no decision here executes a retry.

        TurnRecovery is the sole caller and keeps counters/cancellation outside
        JSON. Reuse the existing command runner and turn-hook configuration:
        final notification cannot veto an outcome, while this policy runs before
        that boundary. A command failure or invalid decision preserves the
        original failure rather than recursively recovering a hook failure.
        """
        for hook in self.turn_error_hooks:
            try:
                result = await _run_hook_command(
                    hook.config.command, payload, hook.config.cwd, hook.config.timeout_ms,
                    cancel_event=cancel_event, create_exec=hook.create_exec,
                    stderr_reporter=hook.stderr_reporter)
                decision = recoveries.RetryDecision.from_output(result)
                if decision is not None:
                    return decision
            except recoveries.Cancelled:
                raise
            except Exception as error:
                if cancel_event.is_set():
                    raise recoveries.Cancelled() from error
                hook.stderr_reporter(
                    f"Turn-error hook {hook.config.hook_id!r} failed:", f"{type(error).__name__}: {error}")
                return recoveries.RetryDecision(None)
        return recoveries.RetryDecision(None)

    async def finish_turn(self, payload):
        # A completed turn cannot be denied or rolled back. Hook failures are
        # diagnostic only, and no payload is built when this list is empty.
        for hook in self.turn_end_hooks:
            try:
                await _run_hook_command(
                    hook.config.command, payload, hook.config.cwd, hook.config.timeout_ms,
                    create_exec=hook.create_exec, stderr_reporter=hook.stderr_reporter)
            except Exception as error:
                hook.stderr_reporter(
                    f"Turn-end hook {hook.config.hook_id!r} failed:", f"{type(error).__name__}: {error}")

    @staticmethod
    def _record_side_effects(invocation, decision):
        invocation.changed_paths.extend(decision.changed_paths)
        if decision.invalidate_all_files:
            invocation.invalidate_all_files = True

    async def _run_pre_hook(self, invocation, registered, cancel_event, gate=False):
        phase = "pre_tool_gate" if gate else "pre_tool_call"
        if cancel_event is not None and cancel_event.is_set():
            raise recoveries.Cancelled()
        try:
            decision = await _call_hook(
                registered.callback, copy.deepcopy(invocation), cancel_event=cancel_event)
            if decision is None:
                decision = PreHookDecision()
            if not isinstance(decision, PreHookDecision):
                raise HookExecutionError(
                    "pre-tool hook returned an invalid decision")
            if decision.action not in ["continue", "deny"]:
                raise HookExecutionError(
                    f"unknown pre-tool action {decision.action!r}")
            if gate and decision.arguments is not _UNSET:
                raise HookExecutionError(
                    "a gate hook cannot replace tool arguments")
            self._record_side_effects(invocation, decision)
            if decision.note:
                invocation.notes.append(decision.note)
            if decision.action == "deny":
                invocation.denied_reason = (
                    decision.message
                    or f"Tool call denied by hook {registered.hook_id}.")
                invocation.denied_by = registered.hook_id
                invocation.hook_records.append(HookRecord(
                    registered.hook_id, phase, "denied",
                    invocation.denied_reason))
                return
            if decision.arguments is not _UNSET:
                before = invocation.effective_arguments
                after = copy.deepcopy(decision.arguments)
                invocation.adjustments.extend(diff_values(
                    before, after, registered.hook_id))
                invocation.effective_arguments = after
                invocation.parse_error = None
                invocation.validation_issues = validate_schema(
                    invocation.schema,
                    invocation.effective_arguments,
                )
            invocation.hook_records.append(HookRecord(
                registered.hook_id, phase, "ok"))
        except (recoveries.Cancelled, asyncio.CancelledError):
            invocation.interrupted_hook(registered, phase)
            raise
        except Exception as error:
            message = (
                f"{type(error).__name__}: {error}")
            invocation.hook_records.append(HookRecord(
                registered.hook_id, phase, "error", message))
            if registered.on_error == "deny":
                invocation.denied_reason = (
                    f"Tool call was not executed because pre-tool hook "
                    f"{registered.hook_id!r} failed: {message}")
                invocation.denied_by = registered.hook_id
            else:
                invocation.notes.append(
                    f"Pre-tool hook {registered.hook_id!r} failed; "
                    f"execution continued: {message}")

    async def prepare(self, invocation, *, cancel_event=None):
        if invocation.parse_error is None:
            if invocation.repair_builtin:
                repaired = repair_tool_input(
                    invocation.schema,
                    invocation.effective_arguments,
                )
                invocation.effective_arguments = repaired.value
                invocation.adjustments.extend(repaired.adjustments)
                invocation.validation_issues = repaired.issues
            else:
                invocation.validation_issues = validate_schema(invocation.schema, invocation.effective_arguments)
        else:
            invocation.validation_issues = [ValidationIssue(
                [],
                "json_parse",
                f"$ is not valid JSON: {invocation.parse_error}",
                expected="object",
                actual_type="invalid_json",
            )]

        for registered in self.pre_hooks:
            if (registered.matcher is not None
                    and not registered.matcher(invocation.tool_name)):
                continue
            await self._run_pre_hook(invocation, registered, cancel_event)
            if invocation.denied_reason:
                return invocation

        if invocation.parse_error is None:
            invocation.validation_issues = validate_schema(
                invocation.schema,
                invocation.effective_arguments,
            )
        if invocation.validation_issues:
            return invocation

        for registered in self.gate_hooks:
            if (registered.matcher is not None
                    and not registered.matcher(invocation.tool_name)):
                continue
            await self._run_pre_hook(invocation, registered, cancel_event, gate=True)
            if invocation.denied_reason:
                return invocation
        return invocation

    async def finish(self, invocation, outcome, *, cancel_event=None):
        for registered in self.post_hooks:
            if cancel_event is not None and cancel_event.is_set():
                break
            if (registered.matcher is not None
                    and not registered.matcher(invocation.tool_name)):
                continue
            try:
                decision = await _call_hook(
                    registered.callback,
                    copy.deepcopy(invocation),
                    copy.deepcopy(outcome),
                    cancel_event=cancel_event,
                )
                if decision is None:
                    decision = PostHookDecision()
                if not isinstance(decision, PostHookDecision):
                    raise HookExecutionError(
                        "post-tool hook returned an invalid decision")
                self._record_side_effects(invocation, decision)
                if decision.note:
                    invocation.notes.append(decision.note)
                invocation.hook_records.append(HookRecord(
                    registered.hook_id, "post_tool_call", "ok"))
            except (recoveries.Cancelled, asyncio.CancelledError) as error:
                invocation.interrupted_hook(registered, 'post_tool_call')
                if isinstance(error, asyncio.CancelledError):
                    raise
                break  # User cancellation cannot undo the handler's result.
            except Exception as error:
                message = f"{type(error).__name__}: {error}"
                invocation.hook_records.append(HookRecord(
                    registered.hook_id,
                    "post_tool_call",
                    "error",
                    message,
                ))
                timing = (
                    "after the tool had already executed"
                    if outcome.executed else "after rejection")
                invocation.notes.append(
                    f"Post-tool hook {registered.hook_id!r} failed "
                    f"{timing}: {message}")


async def _read_stream_limited(stream, limit):
    chunks = []
    size = 0
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            return b"".join(chunks)
        size += len(chunk)
        if size > limit:
            raise HookExecutionError(
                f"hook output exceeded {limit} bytes")
        chunks.append(chunk)


def _hook_environment(environ=None):
    source_environ = os.environ if environ is None else environ
    allowed = {
        "HOME", "LANG", "LC_ALL", "LOGNAME", "PATH", "SHELL",
        "TEMP", "TERM", "TMP", "TMPDIR", "USER",
    }
    if sys.platform == 'win32':
        # Winsock provider loading expands SYSTEMROOT even for an ordinary
        # Python hook importing asyncio. This OS path is not credential state.
        allowed.add('SYSTEMROOT')
    return {
        key: value for key, value in source_environ.items()
        if (key.upper() if sys.platform == 'win32' else key) in allowed or key.startswith("LC_")
    }


async def _run_hook_command(command, payload, cwd, timeout_ms, *, create_exec,
                            stdout_limit=1_000_000,
                            stderr_limit=100_000,
                            stderr_reporter: Callable[..., Any] = diagnostics.report,
                            cancel_event: asyncio.Event | None = None):
    if cancel_event is not None and cancel_event.is_set():
        raise recoveries.Cancelled()
    try:
        # Hook input may contain lossless filename surrogates or decoded
        # provider/log strings. Raw UTF-8 cannot encode those: recovery would
        # stop before policy ever runs. JSON escapes preserve the exact string
        # for the hook's parser; this changes wire spelling, not lookup keys or
        # the logical message. Do not repair/drop characters with encode errors.
        stdin_data = json.dumps(
            payload,
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise HookExecutionError(
            f"hook input is not JSON-compatible: {error}") from error

    async def exchange():
        try:
            process = await create_exec(
                *command, owning=False, cwd=cwd, env=_hook_environment(),
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, close_fds=True)
        except OSError as error:
            raise HookExecutionError(
                f"could not start hook command: {error}") from error
        tasks = []
        stdin_closed = None
        try:
            # Preserve the protocol's close future until its native pipe ends.
            # The writer may be cancelled while its finally is observing it.
            stdin_closed = asyncio.create_task(process.stdin.wait_closed())
            tasks.append(stdin_closed)
            stdout_task = asyncio.create_task(
                _read_stream_limited(process.stdout, stdout_limit))
            tasks.append(stdout_task)
            stderr_task = asyncio.create_task(
                _read_stream_limited(process.stderr, stderr_limit))
            tasks.append(stderr_task)

            async def write_stdin():
                try:
                    process.stdin.write(stdin_data)
                    await process.stdin.drain()
                finally:
                    process.stdin.close()
                    with contextlib.suppress(BrokenPipeError, ConnectionError, OSError):
                        await asyncio.shield(stdin_closed)

            stdin_task = asyncio.create_task(write_stdin())
            tasks.append(stdin_task)
            exit_task = asyncio.create_task(process.wait())
            tasks.append(exit_task)
            exchange_tasks = [stdin_task, stdout_task, stderr_task, exit_task]
            done, _pending = await asyncio.wait(
                exchange_tasks, timeout=None if timeout_ms is None else timeout_ms / 1000,
                return_when=asyncio.FIRST_EXCEPTION)
            for task in done:
                task.result()
            if len(done) != len(exchange_tasks):
                raise HookExecutionError(f"hook timed out after {timeout_ms}ms")
            return stdout_task.result(), stderr_task.result(), exit_task.result()
        finally:
            async def retire():
                for task in tasks:
                    if task is not stdin_closed and not task.done():
                        task.cancel()
                try:
                    # aclose aborts our pipes before joining native retirement;
                    # leader wait alone neither joins that fence nor owns family
                    # release. A completed hook must release its scope too.
                    await process.aclose()
                finally:
                    try:
                        await asyncio.gather(*tasks, return_exceptions=True)
                    finally:
                        host_process.release_group(process)

            await finish_cleanup(retire())

    stdout, stderr, returncode = await _call_hook(exchange, cancel_event=cancel_event)
    # Tool hooks put exceptions into the tool result. Their log is for the
    # operator, not the model, even when the hook failed or denied execution.
    stderr_text = stderr.decode("utf-8", errors="replace").strip()
    if stderr_text:
        stderr_reporter(f"Hook {command[0]!r} stderr:", stderr_text)
    if returncode != 0:
        raise HookExecutionError(f"hook exited with status {returncode}")
    if not stdout.strip():
        return {}
    try:
        result = json.loads(stdout.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise HookExecutionError(
            f"hook stdout is not one JSON object: {error}") from error
    if not isinstance(result, dict):
        raise HookExecutionError(
            "hook stdout JSON must be an object")
    return result


@dataclass
class ExternalHook:
    config: HookSettings
    # A Session-bound capability supplied separately from configuration. It
    # retains the selected state owner and rechecks admission at publication;
    # hook JSON and the reduced child environment never select this authority.
    create_exec: Callable[..., Any]
    stderr_reporter: Callable[..., Any] = diagnostics.report

    def matches(self, tool_name):
        return "*" in self.config.tools or tool_name in self.config.tools

    async def compaction_response(self, payload, cancel_event, file_observations):
        """Both compaction phases run outside tool calls, with no ToolInvocation
        to record changes. Borrow the Session's observations only to clear them.
        Invalidate declared effects BEFORE launch: failure, denial or cancellation
        cannot undo file writes. Reported paths also clear all observations without
        interpreting pathnames. The command runner retains ownership of process
        cleanup and the sanitized environment; no hook JSON selects a launcher.
        """
        if cancel_event.is_set():
            raise recoveries.Cancelled()
        if self.config.workspace_side_effects:
            file_observations.clear()
        result = await _run_hook_command(
            self.config.command, payload, self.config.cwd, self.config.timeout_ms,
            cancel_event=cancel_event, create_exec=self.create_exec, stderr_reporter=self.stderr_reporter)
        changed, invalidate_all = self._side_effects(result)
        if changed or invalidate_all:
            file_observations.clear()
        return result

    def _side_effects(self, result):
        changed_paths = result.get("changed_paths", [])
        if (not isinstance(changed_paths, list)
                or not all(isinstance(path, str)
                           for path in changed_paths)):
            raise HookExecutionError(
                "changed_paths must be a list of strings")
        invalidate_all = (
            self.config.workspace_side_effects and not changed_paths)
        return changed_paths, invalidate_all

    async def pre(self, invocation):
        if not self.matches(invocation.tool_name):
            return PreHookDecision()
        result = await _run_hook_command(
            self.config.command,
            {
                "event": self.config.phase,
                "invocation": invocation.to_hook_dict(),
            },
            self.config.cwd,
            self.config.timeout_ms,
            create_exec=self.create_exec, stderr_reporter=self.stderr_reporter,
        )
        action = result.get("action", "continue")
        arguments = result.get("arguments", _UNSET)
        message = result.get("message")
        note = result.get("note")
        if message is not None and not isinstance(message, str):
            raise HookExecutionError("message must be a string")
        if note is not None and not isinstance(note, str):
            raise HookExecutionError("note must be a string")
        changed_paths, invalidate_all = self._side_effects(result)
        return PreHookDecision(
            action=action,
            arguments=arguments,
            message=message,
            note=note,
            changed_paths=changed_paths,
            invalidate_all_files=invalidate_all,
        )

    async def post(self, invocation, outcome):
        if not self.matches(invocation.tool_name):
            return PostHookDecision()
        result = await _run_hook_command(
            self.config.command,
            {
                "event": "post_tool_call",
                "invocation": invocation.to_hook_dict(),
                "outcome": outcome.to_hook_dict(),
            },
            self.config.cwd,
            self.config.timeout_ms,
            create_exec=self.create_exec, stderr_reporter=self.stderr_reporter,
        )
        note = result.get("note")
        if note is not None and not isinstance(note, str):
            raise HookExecutionError("note must be a string")
        changed_paths, invalidate_all = self._side_effects(result)
        return PostHookDecision(
            note=note,
            changed_paths=changed_paths,
            invalidate_all_files=invalidate_all,
        )


def build_hook_pipeline(definitions, *, create_exec, stderr_reporter=diagnostics.report):
    """Bind decoded Settings.hooks to the runtime's Session-owned creator.

    Settings owns the schema, defaults and order. These wrappers borrow its
    definitions and add only runtime capabilities/callbacks. The creator comes
    from the live owner, never the configuration, invocation JSON or reduced
    child environment; all phases use it with their configured cwd.
    """
    pipeline = ToolHookPipeline()
    for config in definitions:
        hook = ExternalHook(config, create_exec=create_exec, stderr_reporter=stderr_reporter)
        if config.phase == "pre_compact":
            pipeline.pre_compact_hooks.append(hook)
        elif config.phase == "post_compact":
            pipeline.post_compact_hooks.append(hook)
        elif config.phase == "turn_end":
            pipeline.turn_end_hooks.append(hook)
        elif config.phase == "turn_error":
            pipeline.turn_error_hooks.append(hook)
        elif config.phase == "pre_tool_call":
            pipeline.add_pre(config.hook_id, hook.pre,
                             on_error=config.on_error, matcher=hook.matches)
        elif config.phase == "pre_tool_gate":
            pipeline.add_gate(config.hook_id, hook.pre,
                              on_error=config.on_error, matcher=hook.matches)
        else:
            pipeline.add_post(config.hook_id, hook.post,
                              on_error=config.on_error, matcher=hook.matches)
    return pipeline


def adjustment_summary(adjustment):
    path = format_path(adjustment.path)
    messages = {
        "optional_null_omission":
            f"{path}: omitted optional null field",
        "json_encoded_array":
            f"{path}: parsed JSON-encoded array",
        "empty_object_array":
            f"{path}: replaced empty object placeholder with an empty array",
        "bare_string_array":
            f"{path}: wrapped a bare string as a one-item array",
        "custom_hook":
            f"{path}: changed by hook {adjustment.hook!r}",
    }
    return messages.get(
        adjustment.rule,
        f"{path}: adjusted by hook {adjustment.hook!r}",
    )


def invalid_input_message(tool_name, issues):
    lines = [
        f"{tool_name} was not executed because its arguments are invalid:"
    ]
    lines.extend(f"- {issue.message}" for issue in issues)
    lines.append(f"Retry {tool_name} with corrected arguments.")
    return "\n".join(lines)


def tool_result(ok: bool, content, *, process_output=None) -> dict:
    """Carry a known outcome with text or canonical content blocks.

    Read's image results must survive the handler, exception boundary, hooks and
    final envelope without becoming a textual repr of base64. Copy block lists
    at these ownership transfers just as the canonical transcript does; ordinary
    text tools retain their existing conversion. ProcessOutput stays text-only
    presentation metadata, never model content or a second source of status.
    """
    result = {"ok": ok, "content": copy.deepcopy(content) if isinstance(content, list) else str(content)}
    if process_output is not None:
        result["process_output"] = process_outputs.ProcessOutput.from_dict(process_output).to_dict()
    return result
