"""Immediate (non-queueing) commands answer without dequeuing or turns.

/status and the read-only /account form share /ps's monitor-plane delivery:
consumed by the input owner before the FIFO, rendered to the display only,
never appended to the transcript, and never starting a turn -- even while a
turn is busy.
"""

import asyncio
import contextlib
import io
import json
import os
import tempfile
import types
import unittest
from unittest import mock

from settings_fixtures import setUpModule as set_up_default_settings
from config_fixtures import setUpModule as set_up_config
from response_header_fixtures import setUpModule as set_up_response_headers
from test_terminals import RecordingTerminal
from process_lifecycle_fixtures import observe_fixture, observe_fixture_state

from loki_agent import (
    authentications, connections, file_locks, formats, loki, models, openai_models, protocols,
    settings, terminal_frontend, terminals,
)
from loki_agent.provider_controls import ControlAction, ControlResult
from loki_agent.response_headers import Store
from loki_agent.sessions import Session


def setUpModule():
    set_up_config()
    set_up_default_settings()
    # Unit frontends are state owners too; never depend on writable user state.
    set_up_response_headers()


class _FakeReader:
    def __init__(self):
        self.keys = asyncio.Queue()
        self.cancel_event = asyncio.Event()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        pass

    async def read_key(self):
        return await self.keys.get()


class ImmediateCommandTests(unittest.TestCase):
    def setUp(self):
        self.root = self.enterContext(tempfile.TemporaryDirectory())
        self.session = Session(
            shell_cwd=self.root,
            transcript_items=[formats.message_item("user", "busy")])
        self.addCleanup(self.session.response_headers.close)
        self.initial = list(self.session.transcript_items)
        self.enterContext(mock.patch.object(loki, "_DEFAULT_SESSION", self.session))
        self.addCleanup(terminal_frontend._immediate_tasks.clear)
        self.addCleanup(terminal_frontend.terminal.assistant_markdown.reset)
        self.enterContext(mock.patch.object(
            terminal_frontend, "_terminal_activity",
            terminal_frontend.TerminalActivityStatus()))
        self.output = io.StringIO()
        self.errors = self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        self.handled = []

    def test_every_immediate_command_has_exactly_one_handler(self):
        # The delivery table and the handler registry live in different
        # modules: a declaration without a handler would raise KeyError
        # inside the input owner and silently kill the producer. Pin the
        # two tables together, in both directions.
        from loki_agent import command_deliveries
        declared = sorted(
            name for name, spec in command_deliveries._COMMANDS.items()
            if spec.delivery.terminal == command_deliveries.IMMEDIATE)
        self.assertEqual(
            sorted(terminal_frontend._IMMEDIATE_HANDLERS), declared)

    def make_session(self):
        def submit(text):
            consumed = terminal_frontend._submit_immediate(text)
            if consumed:
                self.handled.append(text)
            return consumed

        session = terminals.InputSession(
            fd=0, on_submit=submit, on_queue_size_change=lambda count: None)
        session.reader = _FakeReader()
        return session

    def feed(self, session, text):
        session.reader.keys.put_nowait(terminals.KeyEvent("TEXT", text))
        session.reader.keys.put_nowait(terminals.KeyEvent("ENTER"))

    async def command(self, session, text):
        previous = len(self.handled)
        self.feed(session, text)
        await observe_fixture_state(
            lambda: len(self.handled) > previous, session._producer)
        # Async handlers are scheduled; let them finish before asserting.
        pending = list(terminal_frontend._immediate_tasks)
        if pending:
            await asyncio.gather(*pending)
        self.assertEqual(self.handled[-1], text)
        self.assertEqual(session.user_messages.message_count, 0)
        self.assertEqual(self.session.transcript_items, self.initial)

    def test_command_observes_failed_input_owner(self):
        async def scenario():
            session = self.make_session()
            session._producer = asyncio.get_running_loop().create_future()
            session._producer.set_exception(OSError("input owner failed"))
            before = asyncio.all_tasks()
            with self.assertRaisesRegex(OSError, "input owner failed"):
                await self.command(session, "/ps")
            self.assertFalse(session._producer.cancelled())
            self.assertEqual(asyncio.all_tasks(), before)
        asyncio.run(scenario())

    def test_command_observes_input_owner_exit_before_admission(self):
        async def scenario():
            session = self.make_session()
            session._producer = asyncio.get_running_loop().create_future()
            session._producer.set_result(None)
            before = asyncio.all_tasks()
            with self.assertRaisesRegex(AssertionError, "operation ended before expected fixture event"):
                await self.command(session, "/ps")
            self.assertFalse(session._producer.cancelled())
            self.assertEqual(asyncio.all_tasks(), before)
        asyncio.run(scenario())

    def test_todo_is_a_synchronous_snapshot_during_a_running_turn(self):
        async def scenario():
            self.session.session_todos = [
                {"content": "Inspect\x1b]777;ATTACK\x07", "status": "completed",
                 "priority": "high"},
                {"content": "Implement", "status": "in_progress",
                 "priority": "medium"},
                {"content": "Verify", "status": "pending", "priority": "low"},
            ]
            original_todos = [dict(todo) for todo in self.session.session_todos]
            release = asyncio.Event()
            turn = asyncio.create_task(release.wait())
            terminal_frontend._terminal_activity.set_turn_running(True)
            with mock.patch.object(terminals.os, "isatty", return_value=False), \
                    mock.patch.object(terminal_frontend, "current_model",
                                      return_value="model"), \
                    mock.patch.object(terminal_frontend.terminal,
                                      "markdown_style", True), \
                    mock.patch.object(terminal_frontend,
                                      "restore_output_area_after_input"), \
                    mock.patch.object(loki, "async_chat_completion",
                                      side_effect=AssertionError("turn started")), \
                    contextlib.redirect_stdout(self.output):
                async with self.make_session() as session:
                    try:
                        terminal_frontend._terminal_agent_event({"type": "assistant_start"})
                        terminal_frontend._terminal_agent_event({
                            "type": "assistant_delta", "content": "before **pen"})
                        await self.command(session, "/todo")
                        rendered = self.output.getvalue()
                        self.assertIn("/todo:\nTodos:\n", rendered)
                        self.assertIn("1. [completed] (high) Inspect^[]777;ATTACK^G", rendered)
                        self.assertIn("2. [in_progress] (medium) Implement", rendered)
                        self.assertIn("3. [pending] (low) Verify", rendered)
                        self.assertNotIn("\x1b]777", rendered)
                        self.assertEqual(terminal_frontend._immediate_tasks, set())
                        self.assertFalse(turn.done())
                        self.assertTrue(terminal_frontend._terminal_activity.turn_running)
                        self.assertFalse(session.reader.cancel_event.is_set())
                        self.assertEqual(self.session.session_todos, original_todos)
                        self.assertFalse(self.session.chat_log_dirty)
                        terminal_frontend._terminal_agent_event({
                            "type": "assistant_delta", "content": "ding** after"})
                        terminal_frontend._terminal_agent_event({"type": "assistant_end"})
                    finally:
                        release.set()
                        await turn
            self.assertIn(terminals.BOLD + "pending" + terminals.RESET,
                          self.output.getvalue())

        asyncio.run(scenario())

    def test_todo_reads_current_session_without_caching_or_starting_a_turn(self):
        later = Session(session_todos=[
            {"content": "Restored task", "status": "pending", "priority": "low"}])
        self.addCleanup(later.response_headers.close)
        with mock.patch.object(terminal_frontend, "restore_output_area_after_input"), \
                mock.patch.object(loki, "async_chat_completion",
                                  side_effect=AssertionError("turn started")), \
                contextlib.redirect_stdout(self.output):
            self.assertTrue(terminal_frontend._submit_immediate("/todo"))
            self.assertIn("No todos for this session.", self.output.getvalue())
            with mock.patch.object(loki, "_DEFAULT_SESSION", later):
                self.assertTrue(terminal_frontend._submit_immediate("/todo"))
            self.assertIn("[pending] (low) Restored task", self.output.getvalue())
        self.assertEqual(self.session.transcript_items, self.initial)
        self.assertEqual(later.transcript_items, [])
        self.assertFalse(self.session.chat_log_dirty)
        self.assertFalse(later.chat_log_dirty)

    def test_todo_arguments_and_invalid_restored_entries_do_not_kill_input(self):
        async def scenario():
            self.session.session_todos = [None]
            with mock.patch.object(terminals.os, "isatty", return_value=False), \
                    mock.patch.object(terminal_frontend,
                                      "restore_output_area_after_input"), \
                    contextlib.redirect_stdout(self.output):
                async with self.make_session() as session:
                    await self.command(session, "/todo clear")
                    self.assertIn("[usage: /todo]", self.errors.getvalue())
                    self.assertNotIn("usage: /todo", self.output.getvalue())
                    self.assertEqual(self.session.session_todos, [None])
                    await self.command(session, "/todo")
                    self.assertIn("Could not read the todos saved for this session.", self.errors.getvalue())
                    self.session.session_todos = []
                    await self.command(session, "/todo")
                    self.assertIn("No todos for this session.", self.output.getvalue())
                    self.assertFalse(session._producer.done())
            self.assertFalse(self.session.chat_log_dirty)

        asyncio.run(scenario())

    def test_every_status_form_finishes_without_an_event_loop_or_scheduling(self):
        store = Store(os.path.join(self.root, "status.json"))
        self.addCleanup(store.close)
        self.session.response_headers = store
        self.session.runtime_config = connections.make_runtime_config(
            "https://example.test/chat", protocols.OPENAI_RESPONSES,
            model="model")
        store.observer(self.session.runtime_config.chat_provider.chat_url,
                       None, "model")(200, {"x-remaining": "8"})
        document = store.snapshot()
        session = self.make_session()
        session.user_messages.put_nowait("already queued")
        with mock.patch.object(terminal_frontend,
                               "restore_output_area_after_input"), \
                mock.patch.object(asyncio, "get_running_loop",
                                  side_effect=AssertionError("loop consulted")) as loop, \
                mock.patch.object(asyncio, "create_task",
                                  side_effect=AssertionError("task scheduled")) as schedule, \
                mock.patch("threading.Thread.start",
                           side_effect=AssertionError("thread started")) as thread, \
                mock.patch.object(store, "save", new=mock.Mock(
                    side_effect=AssertionError("async save used"))) as async_save, \
                mock.patch.object(loki, "async_chat_completion",
                                  side_effect=AssertionError("turn started")) as chat:
            for argument in ["", "--json", "all", "all --json", "--json all", "save"]:
                command = f"/status {argument}".rstrip()
                with self.subTest(command=command), \
                        contextlib.redirect_stdout(io.StringIO()) as output:
                    self.assertTrue(session.on_submit(command))
                    answer = output.getvalue().split(command + ":\n", 1)[1]
                    if argument == "save":
                        self.assertIn("Response status saved", answer)
                        with contextlib.closing(Store(store.path)) as saved:
                            self.assertEqual(saved.snapshot(), document)
                        self.assertFalse(store.dirty)
                    else:
                        if "--json" in argument:
                            self.assertEqual(json.loads(answer), document)
                        else:
                            self.assertIn("'x-remaining': '8'", answer)
                        self.assertTrue(store.dirty)
                        self.assertFalse(os.path.exists(store.path))
                    self.assertFalse(terminal_frontend._immediate_tasks)
                    self.assertEqual(session.user_messages.message_count, 1)
                    self.assertEqual(self.session.transcript_items, self.initial)
                    self.assertFalse(self.session.chat_log_dirty)
            loop.assert_not_called()
            schedule.assert_not_called()
            thread.assert_not_called()
            async_save.assert_not_called()
            chat.assert_not_called()

    def test_status_json_is_json_when_account_controls_are_available(self):
        self.session.runtime_config = connections.make_runtime_config(
            authentications.OPENAI_CHATGPT_RESPONSES_URL, protocols.OPENAI_RESPONSES,
            model="model", credential_ref=authentications.CredentialRef.openai_subscription(),
            auth_scheme="openai-subscription", provider_id=models.OPENAI_SUBSCRIPTION_PROVIDER_ID,
            openai_request_profile=openai_models.CodexModelRequestProfile.from_catalog_model({}))
        with mock.patch.object(terminal_frontend, '_emit_immediate_output') as output:
            self.assertTrue(terminal_frontend._submit_immediate("/status all --json"))
            self.assertEqual(json.loads(output.call_args.args[1]), self.session.response_headers.snapshot())
            self.assertTrue(terminal_frontend._submit_immediate("/status all"))
            self.assertIn("Live account data: /account usage, /account resets", output.call_args.args[1])
        self.assertFalse(terminal_frontend._immediate_tasks)
        self.assertEqual(self.session.transcript_items, self.initial)

    def test_status_finishes_inline_during_a_running_turn(self):
        async def scenario():
            store = Store(os.path.join(self.root, "status.json"))
            self.addCleanup(store.close)
            observe = store.observer("https://example.test/chat", None, "model")
            observe(200, {"x-remaining": "8"})
            self.session.response_headers = store
            release = asyncio.Event()
            session = self.make_session()
            turn = asyncio.create_task(release.wait())
            terminal_frontend._terminal_activity.set_turn_running(True)
            with mock.patch.object(terminal_frontend.terminal,
                                   "markdown_style", True), \
                    mock.patch.object(terminal_frontend, "current_model",
                                      return_value="model"), \
                    mock.patch.object(terminal_frontend,
                                      "restore_output_area_after_input"), \
                    mock.patch.object(loki, "async_chat_completion",
                                      side_effect=AssertionError("turn started")), \
                    contextlib.redirect_stdout(self.output):
                session.user_messages.put_nowait("already queued")
                session.reader.cancel_event.set()
                try:
                    terminal_frontend._terminal_agent_event({"type": "assistant_start"})
                    terminal_frontend._terminal_agent_event({
                        "type": "assistant_delta", "content": "before **pen"})
                    # This response must not run between the monitor snapshot,
                    # publication and dirty reset. It belongs to the next tick.
                    asyncio.get_running_loop().call_soon(
                        observe, 200, {"x-remaining": "9"})
                    self.assertTrue(session.on_submit("/status all"))
                    self.assertIn("'x-remaining': '8'", self.output.getvalue())
                    self.assertTrue(session.on_submit("/status save"))
                    self.assertIn("Response status saved", self.output.getvalue())
                    self.assertFalse(store.dirty)
                    self.assertFalse(terminal_frontend._immediate_tasks)
                    self.assertFalse(turn.done())
                    self.assertTrue(terminal_frontend._terminal_activity.turn_running)
                    self.assertEqual(session.user_messages.pending_entries()[0].text,
                                     "already queued")
                    self.assertTrue(session.reader.cancel_event.is_set())
                    self.assertEqual(self.session.transcript_items, self.initial)
                    self.assertFalse(self.session.chat_log_dirty)
                    await asyncio.sleep(0)
                    self.assertTrue(store.dirty)
                    self.assertEqual(store.snapshot()["endpoints"][0]["headers"]
                                     ["x-remaining"]["value"], "9")
                    with contextlib.closing(Store(store.path)) as saved:
                        self.assertEqual(saved.snapshot()["endpoints"][0]["headers"]
                                         ["x-remaining"]["value"], "8")
                    terminal_frontend._terminal_agent_event({
                        "type": "assistant_delta", "content": "ding** after"})
                    terminal_frontend._terminal_agent_event({"type": "assistant_end"})
                finally:
                    release.set()
                    await turn
                    await terminal_frontend._cancel_immediate_tasks(session)
            self.assertIn(terminals.BOLD + "pending" + terminals.RESET,
                          self.output.getvalue())

        asyncio.run(scenario())

    def test_status_save_reports_busy_inline_and_keeps_observations_for_retry(self):
        store = Store(os.path.join(self.root, "status.json"))
        self.addCleanup(store.close)
        observe = store.observer("https://example.test/chat", None, "model")
        observe(200, {"x-remaining": "8"})
        self.assertTrue(store.try_save())
        self.session.response_headers = store
        observe(200, {"x-remaining": "5"})
        with mock.patch.object(terminal_frontend,
                               "restore_output_area_after_input"), \
                contextlib.redirect_stdout(self.output):
            with mock.patch.object(file_locks, "try_lock_exclusive",
                                   side_effect=BlockingIOError) as lock:
                self.assertTrue(terminal_frontend._submit_immediate("/status save"))
                lock.assert_called_once()
            self.assertIn("Could not save response status: response status snapshot is busy",
                          self.errors.getvalue())
            self.assertNotIn("busy", self.output.getvalue())
            self.assertNotIn("Response status saved", self.output.getvalue())
            self.assertTrue(store.dirty)
            with contextlib.closing(Store(store.path)) as saved:
                self.assertEqual(saved.snapshot()["endpoints"][0]["headers"]
                                 ["x-remaining"]["value"], "8")
            self.assertFalse(terminal_frontend._immediate_tasks)
            self.assertTrue(terminal_frontend._submit_immediate("/status save"))
            self.assertFalse(store.dirty)
            with contextlib.closing(Store(store.path)) as saved:
                self.assertEqual(saved.snapshot()["endpoints"][0]["headers"]
                                 ["x-remaining"]["value"], "5")

    def test_status_failures_do_not_kill_the_input_owner(self):
        async def scenario():
            store = Store(os.path.join(self.root, "status.json"))
            self.addCleanup(store.close)
            store.observer("https://example.test/chat", None, "model")(
                200, {"x-remaining": "8"})
            self.session.response_headers = store
            with mock.patch.object(terminals.os, "isatty", return_value=False), \
                    mock.patch.object(terminal_frontend,
                                      "restore_output_area_after_input"), \
                    contextlib.redirect_stdout(self.output):
                async with self.make_session() as session:
                    for error in [OSError("unavailable\x1b]777;ATTACK\x07"),
                                  RuntimeError("unexpected failure")]:
                        with mock.patch.object(store, "snapshot", side_effect=error):
                            await self.command(session, "/status all")
                        self.assertFalse(session._producer.done())
                        self.assertFalse(terminal_frontend._immediate_tasks)
                    with mock.patch.object(terminal_frontend, "_emit_immediate_output",
                                           side_effect=OSError("display closed")):
                        await self.command(session, "/status all")
                    self.assertIn("[/status all: display closed]", self.errors.getvalue())
                    await self.command(session, "/status all")
                    self.assertFalse(session._producer.done())
            rendered = self.output.getvalue()
            self.assertNotIn("unavailable", rendered)
            self.assertNotIn("unexpected failure", rendered)
            self.assertIn("Could not read response status: unavailable^[]777;ATTACK^G", self.errors.getvalue())
            self.assertNotIn("\x1b]777", self.errors.getvalue())
            self.assertIn("Command failed: unexpected failure", self.errors.getvalue())
            self.assertIn("'x-remaining': '8'", rendered)
            self.assertTrue(store.dirty)
            self.assertFalse(os.path.exists(store.path))
            self.assertFalse(self.session.chat_log_dirty)

        asyncio.run(scenario())

    def test_status_is_not_consumed_as_a_modal_answer(self):
        async def scenario():
            with mock.patch.object(terminals.os, "isatty", return_value=False), \
                    mock.patch.object(terminal_frontend,
                                      "restore_output_area_after_input"), \
                    contextlib.redirect_stdout(self.output):
                session = self.make_session()
                session.user_messages.put_nowait("already queued")
                async with session:
                    async with session.modal() as modal:
                        self.feed(session, "/status all")
                        self.feed(session, "chosen answer")
                        self.assertEqual(await modal.prompt("Choice: "), "chosen answer")
                        self.assertEqual(self.handled, ["/status all"])
                        self.assertIn("/status all:\nAll known connections", self.output.getvalue())
                        self.assertFalse(terminal_frontend._immediate_tasks)
                        self.assertEqual(session.user_messages.message_count, 1)
                        self.assertEqual(self.session.transcript_items, self.initial)

        asyncio.run(scenario())

    def test_account_read_is_immediate_modal_free_and_hints_actions(self):
        async def scenario():
            action = ControlAction(
                id="reset", title="Reset", confirm="Reset?", run=None)
            spec = mock.Mock()
            spec.read = mock.AsyncMock(return_value=ControlResult(
                lines=["usage: fine"], actions=[action]))

            from loki_agent import provider_controls
            with mock.patch.object(terminals.os, "isatty",
                                   return_value=False), \
                    mock.patch.object(
                        terminal_frontend,
                        "restore_output_area_after_input"), \
                    mock.patch.object(
                        provider_controls, "find_control",
                        return_value=spec), \
                    contextlib.redirect_stdout(self.output):
                async with self.make_session() as session:
                    await self.command(session, "/account usage")
            spec.read.assert_awaited_once()
            rendered = self.output.getvalue()
            self.assertIn("usage: fine", rendered)
            self.assertIn(
                "Actions (run /account usage ACTION to perform one;", rendered)
            self.assertIn("  reset - Reset", rendered)
            # The monitor plane never takes the reader: no modal prompt line.
            self.assertNotIn("[y/N]", rendered)

        asyncio.run(scenario())

    def assert_delayed_account_block(self, *, error=None):
        from loki_agent import provider_controls

        async def scenario():
            read_started = asyncio.Event()
            release_read = asyncio.Event()
            turn_started = asyncio.Event()
            release_turn = asyncio.Event()

            async def gated_read(context):
                read_started.set()
                await release_read.wait()
                if error is not None:
                    raise error
                return ControlResult(lines=["ACCOUNT-RESULT"])

            async def streaming_turn():
                terminal_frontend._terminal_activity.set_turn_running(True)
                terminal_frontend._terminal_agent_event({
                    "type": "assistant_start"})
                turn_started.set()
                await release_turn.wait()
                terminal_frontend._terminal_agent_event({
                    "type": "assistant_delta", "content": "ASSISTANT-PART-B"})
                terminal_frontend._terminal_agent_event({"type": "assistant_end"})
                terminal_frontend._terminal_activity.set_turn_running(False)

            spec = mock.Mock(read=gated_read)
            with mock.patch.object(terminals.os, "isatty", return_value=False), \
                    mock.patch.object(terminal_frontend.terminal,
                                      "markdown_style", False), \
                    mock.patch.object(terminal_frontend, "current_model",
                                      return_value="model"), \
                    mock.patch.object(terminal_frontend,
                                      "restore_output_area_after_input"), \
                    mock.patch.object(provider_controls, "find_control",
                                      return_value=spec), \
                    contextlib.redirect_stdout(self.output):
                session = self.make_session()
                session._producer = asyncio.create_task(session._produce())
                turn = asyncio.create_task(streaming_turn())
                try:
                    await observe_fixture(turn_started.wait(), turn)
                    previous = len(self.handled)
                    self.feed(session, "/account usage")
                    await observe_fixture_state(
                        lambda: len(self.handled) > previous, session._producer)
                    handlers = list(terminal_frontend._immediate_tasks)
                    self.assertTrue(handlers)
                    await observe_fixture(
                        read_started.wait(), session._producer, *handlers)
                    # Move the streaming cursor AFTER the admission echo,
                    # before completing the delayed network read.
                    terminal_frontend._terminal_agent_event({
                        "type": "assistant_delta",
                        "content": "ASSISTANT-PART-A"})
                    release_read.set()
                    if error is None:
                        answer = "ACCOUNT-RESULT"
                    elif isinstance(error, OSError):
                        answer = f"Could not read account usage: {error}"
                    else:
                        answer = f"Command failed: {error}"
                    await asyncio.gather(*handlers)
                    # Join the admitted read, not the still-blocked turn. Missing
                    # rendering then fails the assertion instead of hanging.
                    self.assertFalse(turn.done())
                    self.assertTrue(terminal_frontend._terminal_activity.turn_running)
                    if error is None:
                        self.assertIn(f"ASSISTANT-PART-A\n/account usage:\n{answer}\n", self.output.getvalue())
                        self.assertEqual(self.errors.getvalue(), "")
                    else:
                        self.assertEqual(self.errors.getvalue(), f"[/account usage: {answer}]\n")
                        self.assertNotIn(answer, self.output.getvalue())
                    self.assertTrue(terminal_frontend.terminal.assistant_markdown.active)
                    self.assertEqual(session.user_messages.message_count, 0)
                    self.assertEqual(self.session.transcript_items, self.initial)
                    self.assertFalse(session.reader.cancel_event.is_set())
                finally:
                    release_turn.set()
                    await turn
                    await session._pause()
                    await terminal_frontend._cancel_immediate_tasks(session)
            before = "\n" if error is None else "ASSISTANT-PART-A"
            self.assertIn(before + "ASSISTANT-PART-B", self.output.getvalue())

        asyncio.run(scenario())

    def test_delayed_account_answer_is_isolated_and_visible_during_turn(self):
        self.assert_delayed_account_block()

    def test_delayed_account_error_is_isolated_and_visible_during_turn(self):
        self.assert_delayed_account_block(error=OSError("account unavailable"))

    def test_unexpected_delayed_error_is_isolated_and_visible_during_turn(self):
        self.assert_delayed_account_block(error=RuntimeError("account failed"))

    def test_monitor_output_preserves_split_markdown_and_escapes_ansi(self):
        with mock.patch.object(terminal_frontend.terminal, "markdown_style", True), \
                mock.patch.object(terminal_frontend, "current_model",
                                  return_value="model"), \
                mock.patch.object(terminal_frontend,
                                  "restore_output_area_after_input"), \
                contextlib.redirect_stdout(self.output):
            terminal_frontend._terminal_agent_event({"type": "assistant_start"})
            terminal_frontend._terminal_agent_event({
                "type": "assistant_delta", "content": "before **pen"})
            terminal_frontend._emit_immediate_output(
                "/account usage", "ACCOUNT\x1b]777;ATTACK\x07")
            terminal_frontend._terminal_agent_event({
                "type": "assistant_delta", "content": "ding** after"})
            terminal_frontend._terminal_agent_event({"type": "assistant_end"})
        rendered = self.output.getvalue()
        self.assertIn("before \n/account usage:\nACCOUNT^[]777;ATTACK^G\n", rendered)
        self.assertNotIn("\x1b]777", rendered)
        self.assertIn(terminals.BOLD + "pending" + terminals.RESET, rendered)

    def test_account_read_failure_is_reported_not_fatal(self):
        async def scenario():
            from loki_agent import provider_controls, authentications
            spec = mock.Mock()
            spec.read = mock.AsyncMock(
                side_effect=authentications.CredentialError("no key"))
            errors = io.StringIO()
            with mock.patch.object(terminals.os, "isatty",
                                   return_value=False), \
                    mock.patch.object(
                        terminal_frontend,
                        "restore_output_area_after_input"), \
                    mock.patch.object(
                        provider_controls, "find_control",
                        return_value=spec), \
                    contextlib.redirect_stdout(self.output), \
                    contextlib.redirect_stderr(errors):
                async with self.make_session() as session:
                    await self.command(session, "/account usage")
            self.assertEqual(errors.getvalue(), "[/account usage: Could not read account usage: no key]\n")
            self.assertNotIn("no key", self.output.getvalue())

        asyncio.run(scenario())

    def test_extra_account_operands_report_usage_without_reading_or_acting(self):
        from loki_agent import provider_controls
        for command in ["/account usage reset extra",
                        "/account usage reset extra --json"]:
            with self.subTest(command=command), \
                    mock.patch.object(provider_controls, "find_control") as lookup, \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                asyncio.run(terminal_frontend.run_account_controls_async(
                    command, self.session))
                self.assertEqual(output.getvalue(), "")
                self.assertIn("[usage: /account [CONTROL [ACTION]] [--json]]", self.errors.getvalue())
                lookup.assert_not_called()

    def test_account_read_keeps_admitted_context_while_status_uses_current_session(self):
        from loki_agent import provider_controls
        profile = models.ReasoningEffortProfile(["low", "max"], default="low")
        admitted = connections.make_runtime_config(
            "https://admitted.example/v1/responses", protocols.OPENAI_RESPONSES,
            model="admitted-A", reasoning_effort_profile=profile)
        current = connections.make_runtime_config(
            "https://current.example/v1/responses", protocols.OPENAI_RESPONSES,
            model="current-B", reasoning_effort_profile=profile)
        authority_a, authority_b = object(), object()
        later_headers = Store(os.path.join(self.root, "later-headers.json"))
        self.addCleanup(later_headers.close)
        later = Session(
            shell_cwd=self.root, runtime_config=current,
            credential_authority=authority_b, reasoning_effort_preference="max",
            response_headers=later_headers)
        seen = {}

        async def scenario():
            started = asyncio.Event()
            release = asyncio.Event()

            async def read(context):
                seen["config"] = context.config
                seen["authority"] = context.credential_authority
                started.set()
                await release.wait()
                return ControlResult(lines=["ACCOUNT-A"])

            loki.apply_runtime_config(admitted)
            self.session.credential_authority = authority_a
            input_owner = types.SimpleNamespace(on_submit=terminal_frontend._submit_immediate)
            with mock.patch.object(provider_controls, "find_control", return_value=mock.Mock(read=read)), \
                    mock.patch.object(terminal_frontend, "restore_output_area_after_input"), \
                    contextlib.redirect_stdout(self.output):
                try:
                    self.assertTrue(input_owner.on_submit("/account usage"))
                    # Replace the current session before the task can start.
                    with mock.patch.object(loki, "_DEFAULT_SESSION", later):
                        await asyncio.sleep(0)
                        self.assertTrue(started.is_set())
                        self.assertIs(seen["config"], admitted)
                        self.assertIs(seen["authority"], authority_a)
                        self.assertNotIn("ACCOUNT-A", self.output.getvalue())
                        with contextlib.redirect_stdout(io.StringIO()) as before:
                            terminal_frontend._write_status_text()
                        self.assertIn("API: current.example", before.getvalue())
                        self.assertIn("Model: current-B, Effort: max, Context:", before.getvalue())
                        release.set()
                        await asyncio.gather(*list(terminal_frontend._immediate_tasks))
                        self.assertIn("ACCOUNT-A", self.output.getvalue())
                        with contextlib.redirect_stdout(io.StringIO()) as after:
                            terminal_frontend._write_status_text()
                        self.assertEqual(after.getvalue(), before.getvalue())
                finally:
                    release.set()
                    await terminal_frontend._cancel_immediate_tasks(input_owner)

        asyncio.run(scenario())

    def test_status_callback_paints_during_modal_gap_without_consuming_input(self):
        class Output(io.StringIO):
            def fileno(self):
                return 1

        async def scenario():
            read_fd, write_fd = os.pipe()
            output = Output()
            recorder = RecordingTerminal()
            try:
                with mock.patch.object(loki, "run_ps", return_value="PS-IN-MODAL") as ps, \
                        contextlib.redirect_stdout(output):
                    owner = terminals.InputSession(fd=read_fd, on_submit=terminal_frontend._submit_immediate)
                    async with owner:
                        async with owner.modal() as modal:
                            os.write(write_fd, b"/ps\ranswer\r")
                            self.assertEqual(await modal.prompt("Choice: "), "answer")
                            ps.assert_called_once_with("")
                            self.assertIn("PS-IN-MODAL", output.getvalue())
                            self.assertIsNone(owner._producer)
                            self.assertFalse(modal.reading)
                            loki.apply_runtime_config(connections.make_runtime_config(
                                "https://current.example/v1/responses", protocols.OPENAI_RESPONSES,
                                model="current-B", reasoning_effort_profile=models.ReasoningEffortProfile(
                                    ["low", "max"], default="low")))
                            loki.set_thinking_controls({"effort": "max"}, persist=False)

                            async def background_change():
                                terminal_frontend._redraw_status()

                            # Model/account workflows await provider data here:
                            # the normal producer is paused and no modal prompt
                            # is reading. Rendering must not need either one.
                            with mock.patch.object(terminals, "terminal", recorder), \
                                    mock.patch.object(terminals.os, "isatty", return_value=True):
                                await asyncio.create_task(background_change())
                            self.assertIn("Model: current-B, Effort: max, Context:", output.getvalue())
                            self.assertIn(("set_clipping_region", *terminals.status_area), recorder.calls)
                            self.assertIn(("restore_cursor_position",), recorder.calls)
                            self.assertEqual(recorder.calls[-3:], [
                                ("reset_colors_and_flags",), ("end_synchronized_update",), ("flush",)])
                            self.assertIsNone(owner._producer)
                            self.assertFalse(modal.reading)
                            self.assertEqual(owner.user_messages.message_count, 0)
                            self.assertEqual(self.session.transcript_items, self.initial)
            finally:
                os.close(read_fd)
                os.close(write_fd)

        asyncio.run(scenario())

    def test_status_save_finishes_on_the_current_store_before_returning(self):
        first = types.SimpleNamespace(try_save=mock.Mock(return_value=True))
        later = types.SimpleNamespace(try_save=mock.Mock(return_value=True))
        self.session.response_headers = first
        with mock.patch.object(terminal_frontend,
                               "restore_output_area_after_input"), \
                contextlib.redirect_stdout(self.output):
            self.assertTrue(terminal_frontend._submit_immediate("/status save"))
            first.try_save.assert_called_once_with()
            later.try_save.assert_not_called()
            self.assertIn("Response status saved", self.output.getvalue())
            self.session.response_headers = later
            self.assertTrue(terminal_frontend._submit_immediate("/status save"))
            first.try_save.assert_called_once_with()
            later.try_save.assert_called_once_with()
            self.assertFalse(terminal_frontend._immediate_tasks)

    def test_pending_reads_are_cancelled_and_joined_before_every_frontend_exit(self):
        from loki_agent import provider_controls
        from loki_agent.credentials import CredentialStore
        from test_loki_tool_loop import ScriptedInputSession

        async def scenario(mode):
            started = asyncio.Event()
            release = asyncio.Event()
            cancellation = asyncio.Event()
            events = []
            attempted_admissions = []

            class GatedInput(ScriptedInputSession):
                async def get(inner):
                    self.assertTrue(inner.on_submit("/account usage"))
                    handlers = list(terminal_frontend._immediate_tasks)
                    self.assertEqual(len(handlers), 1)
                    await observe_fixture(started.wait(), handlers[0])
                    if mode == "exception":
                        raise RuntimeError("input failed")
                    if mode == "cancel":
                        await asyncio.Event().wait()
                    return None if mode == "eof" else "/quit"

                async def __aexit__(inner, *args):
                    events.append("input closed")

            input_owner = GatedInput([])

            async def read(context):
                started.set()
                try:
                    await release.wait()
                    return ControlResult(lines=["LATE-ANSWER"])
                except asyncio.CancelledError:
                    cancellation.set()
                    # Shutdown must close admission before it awaits reads;
                    # otherwise the still-running producer can add a task.
                    attempted_admissions.append(
                        input_owner.on_submit("/account usage"))
                    raise
                finally:
                    events.append("read ended")

            def open_input(**kwargs):
                input_owner.on_submit = kwargs["on_submit"]
                return input_owner

            spec = mock.Mock(read=read)
            # Direct async_main bypasses the production Session owner. Retire
            # this invocation on its own loop, after frontend cancellation/join;
            # a later invocation must acquire a fresh Session.
            session = Session(shell_cwd=self.root)
            self.addCleanup(session.response_headers.close)
            with mock.patch.object(loki, "_DEFAULT_SESSION", session), \
                    mock.patch.object(loki, "CREDENTIALS", CredentialStore({})), \
                    mock.patch.object(terminal_frontend, "input_session",
                                      side_effect=open_input), \
                    mock.patch.object(terminal_frontend, "new_chat_log_path",
                                      return_value=os.path.join(self.root, "chat.json")), \
                    mock.patch.object(terminal_frontend,
                                      "restore_output_area_after_input"), \
                    mock.patch.object(provider_controls, "find_control",
                                      return_value=spec), \
                    contextlib.redirect_stdout(self.output), \
                    contextlib.redirect_stderr(io.StringIO()):
                try:
                    frontend = asyncio.create_task(terminal_frontend.async_main([], settings.Settings()))
                    try:
                        if mode == "cancel":
                            await observe_fixture(started.wait(), frontend)
                            frontend.cancel()
                            with self.assertRaises(asyncio.CancelledError):
                                await frontend
                        elif mode == "exception":
                            with self.assertRaisesRegex(RuntimeError, "input failed"):
                                await frontend
                        else:
                            self.assertEqual(await frontend, 0)
                    finally:
                        if not frontend.done():
                            frontend.cancel()
                        await asyncio.gather(frontend, return_exceptions=True)
                    self.assertTrue(cancellation.is_set())
                    self.assertEqual(events, ["read ended", "input closed"])
                    self.assertEqual(attempted_admissions, [False])
                    self.assertFalse(terminal_frontend._immediate_tasks)
                    output_at_exit = self.output.getvalue()
                    release.set()
                    await asyncio.sleep(0)
                    self.assertEqual(self.output.getvalue(), output_at_exit)
                    self.assertNotIn("LATE-ANSWER", output_at_exit)
                finally:
                    await session.close_state()
            with self.assertRaises(ValueError):
                session.response_headers.snapshot()

        for mode in ["quit", "eof", "exception", "cancel"]:
            with self.subTest(mode=mode):
                asyncio.run(scenario(mode))

    def test_cancellation_before_task_start_closes_the_handler_coroutine(self):
        import gc
        import warnings

        async def scenario():
            input_owner = types.SimpleNamespace(
                on_submit=terminal_frontend._submit_immediate)
            with mock.patch.object(terminal_frontend,
                                   "restore_output_area_after_input"), \
                    contextlib.redirect_stdout(self.output):
                self.assertTrue(input_owner.on_submit("/account usage"))
                # No event-loop tick between admission and shutdown.
                await terminal_frontend._cancel_immediate_tasks(input_owner)
            self.assertFalse(terminal_frontend._immediate_tasks)

        with warnings.catch_warnings(record=True) as warnings_seen:
            warnings.simplefilter("always", RuntimeWarning)
            asyncio.run(scenario())
            gc.collect()
        self.assertFalse(any("was never awaited" in str(item.message)
                             for item in warnings_seen))

    def test_output_failure_is_observed_without_affecting_the_turn(self):
        from loki_agent import provider_controls

        async def scenario():
            spec = mock.Mock(read=mock.AsyncMock(
                return_value=ControlResult(lines=["answer"])))
            with mock.patch.object(provider_controls, "find_control",
                                   return_value=spec), \
                    mock.patch.object(terminal_frontend,
                                      "restore_output_area_after_input"), \
                    mock.patch.object(terminal_frontend, "_emit_immediate_output",
                                      side_effect=OSError("display closed")), \
                    contextlib.redirect_stdout(self.output):
                self.assertTrue(terminal_frontend._submit_immediate("/account usage"))
                await asyncio.gather(*list(terminal_frontend._immediate_tasks))
            self.assertEqual(self.errors.getvalue(), "[/account usage: display closed]\n")
            self.assertNotIn("display closed", self.output.getvalue())
            self.assertEqual(self.session.transcript_items, self.initial)

        asyncio.run(scenario())

    def test_interactive_account_forms_still_queue(self):
        # The bare listing and CONTROL ACTION stay queued: they interact and
        # must not take the reader from a running turn.
        for text in ["/account", "/account usage reset"]:
            with self.subTest(text=text):
                self.assertFalse(terminal_frontend._submit_immediate(text))


class ImmediateQueueTests(unittest.TestCase):
    """/queue snapshots the FIFO and staged images without consuming."""

    text_collection = "texts"
    image_collection = "images"

    def setUp(self):
        self.root = self.enterContext(tempfile.TemporaryDirectory())
        self.session = Session(
            shell_cwd=self.root,
            transcript_items=[formats.message_item("user", "busy")])
        self.addCleanup(self.session.response_headers.close)
        self.initial = list(self.session.transcript_items)
        self.enterContext(mock.patch.object(loki, "_DEFAULT_SESSION", self.session))
        self.output = io.StringIO()
        self.errors = self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        self.handled = []
        self.enterContext(mock.patch.object(
            terminal_frontend, "_queued_inputs", terminal_frontend._QueuedInputs()))
        self.addCleanup(terminal_frontend._immediate_tasks.clear)
        self.addCleanup(terminal_frontend._queued_inputs.reset, None)

    @staticmethod
    def pending_texts(session):
        return [entry.text for entry in session.user_messages.pending_entries()]

    async def enqueue(self, session, text):
        session.reader.keys.put_nowait(terminals.KeyEvent("TEXT", text))
        session.reader.keys.put_nowait(terminals.KeyEvent("ENTER"))
        await observe_fixture_state(
            lambda: text in self.pending_texts(session), session._producer)

    async def command(self, session, text):
        previous = len(self.handled)
        session.reader.keys.put_nowait(terminals.KeyEvent("TEXT", text))
        session.reader.keys.put_nowait(terminals.KeyEvent("ENTER"))
        await observe_fixture_state(
            lambda: len(self.handled) > previous, session._producer)
        self.assertEqual(self.handled[-1], text)
        self.assertEqual(self.session.transcript_items, self.initial)

    def run_queue_scenario(self, script):
        async def scenario():
            def submit(text):
                consumed = terminal_frontend._submit_immediate(text)
                if consumed:
                    self.handled.append(text)
                return consumed

            with mock.patch.object(terminals.os, "isatty",
                                   return_value=False), \
                    mock.patch.object(
                        terminal_frontend,
                        "restore_output_area_after_input"), \
                    contextlib.redirect_stdout(self.output):
                session = terminals.InputSession(
                    fd=0, on_submit=submit,
                    on_queue_size_change=lambda count: None)
                session.reader = _FakeReader()
                terminal_frontend._queued_inputs.reset(session)
                async with session:
                    await script(session)

        asyncio.run(scenario())

    def test_bare_queue_lists_counts_and_subcommands(self):
        async def script(session):
            await self.enqueue(session, "first")
            await self.enqueue(session, "second")
            terminal_frontend._queued_inputs.stage_media(
                types.SimpleNamespace(
                    path="/tmp/x.png", media_type="image/png",
                    byte_size=12))
            await self.command(session, "/queue")
            # Listing never consumes: both prompts are still queued.
            self.assertEqual(session.user_messages.message_count, 2)
            self.assertEqual(
                self.pending_texts(session),
                ["first", "second"])

        self.run_queue_scenario(script)
        rendered = self.output.getvalue()
        self.assertIn("Queued texts: 2; staged images: 1; staged audio: 0.", rendered)
        self.assertIn(
            "Subcommands: /queue texts (or txt), /queue images (or img), /queue audio, /queue media.", rendered)

    def test_queue_texts_lists_ids_in_send_order_and_escapes_ansi(self):
        async def script(session):
            await self.enqueue(session, "first")
            await self.enqueue(session, "evil\x1b]777;QUEUE_ATTACK\x07tail")
            await self.command(session, f"/queue {self.text_collection}")
            self.assertEqual(session.user_messages.message_count, 2)

        self.run_queue_scenario(script)
        rendered = self.output.getvalue()
        self.assertIn("Queued texts (send order):", rendered)
        self.assertIn("[id 1] first", rendered)
        self.assertIn("[id 2] evil^[]777;QUEUE_ATTACK^Gtail", rendered)
        self.assertNotIn("\x1b]777", rendered)

    def test_queue_images_lists_staged_entries_and_empty_state(self):
        async def script(session):
            await self.command(session, f"/queue {self.image_collection}")
            terminal_frontend._queued_inputs.stage_media(
                types.SimpleNamespace(
                    path="/home/dannym/x.webp", media_type="image/webp",
                    byte_size=4096))
            await self.command(session, f"/queue {self.image_collection}")

        self.run_queue_scenario(script)
        rendered = self.output.getvalue()
        self.assertIn("No staged images.", rendered)
        self.assertIn("Staged images (sent with the next prompt):", rendered)
        self.assertIn(
            "[id 1] /home/dannym/x.webp (image/webp, 4096 bytes)", rendered)

    def test_queue_texts_empty_state_and_unknown_subcommand(self):
        invalid = ["bogus", "txts", "imgx", "tx", "im", "TXT", "IMG"]

        async def script(session):
            await self.command(session, f"/queue {self.text_collection}")
            for collection in invalid:
                start = len(self.errors.getvalue())
                await self.command(session, f"/queue {collection}")
                self.assertIn("usage: /queue", self.errors.getvalue()[start:])

        self.run_queue_scenario(script)
        rendered = self.output.getvalue()
        self.assertIn("No queued texts anymore.", rendered)
        self.assertNotIn("usage: /queue", rendered)
        self.assertIn(
            "usage: /queue [texts | txt | images | img | audio | media] "
            "[delete ID | move ID before OTHER_ID | move ID end | edit ID TEXT]", self.errors.getvalue())
        self.assertEqual(len(self.handled), 1 + len(invalid))

    def test_queue_texts_delete_removes_and_relists(self):
        async def script(session):
            for text in ["first", "second", "third"]:
                await self.enqueue(session, text)
            await self.command(session, f"/queue {self.text_collection} delete 2")
            self.assertEqual(
                self.pending_texts(session), ["first", "third"])
            self.assertEqual(session.user_messages.message_count, 2)

        self.run_queue_scenario(script)
        rendered = self.output.getvalue()
        self.assertNotIn("[id 2] second\n", rendered)
        self.assertIn("[id 1] first", rendered)
        self.assertIn("[id 3] third", rendered)
        self.assertNotIn("[id 2] third", rendered)

    def test_queue_texts_move_reorders_and_relists(self):
        async def script(session):
            for text in ["first", "second", "third"]:
                await self.enqueue(session, text)
            await self.command(session, f"/queue {self.text_collection} move 1 end")
            self.assertEqual(
                self.pending_texts(session),
                ["second", "third", "first"])

        self.run_queue_scenario(script)
        rendered = self.output.getvalue()
        self.assertIn("[id 2] second", rendered)
        self.assertIn("[id 1] first", rendered)

    def test_queue_texts_edit_replaces_text_only(self):
        replacement = "replacement  txt  img text"

        async def script(session):
            for text in ["first", "second"]:
                await self.enqueue(session, text)
            await self.command(
                session, f"/queue {self.text_collection} edit 2 {replacement}")
            self.assertEqual(
                self.pending_texts(session),
                ["first", replacement])
            self.assertEqual(session.user_messages.message_count, 2)

        self.run_queue_scenario(script)
        rendered = self.output.getvalue()
        self.assertIn(f"[id 2] {replacement}", rendered)
        self.assertNotIn("[id 2] second\n", rendered)
        self.assertIn("[id 1] first", rendered)

    def test_queue_texts_edit_escapes_replacement_ansi(self):
        async def script(session):
            await self.enqueue(session, "first")
            await self.command(session, f"/queue {self.text_collection} edit 1 x\x1b]777;EDIT^G")
            self.assertEqual(
                self.pending_texts(session),
                ["x\x1b]777;EDIT^G"])

        self.run_queue_scenario(script)
        rendered = self.output.getvalue()
        self.assertIn("x^[]777;EDIT^G", rendered)
        self.assertNotIn("\x1b]777", rendered)

    def test_queue_texts_rejects_missing_and_malformed_ids(self):
        async def script(session):
            await self.enqueue(session, "first")
            await self.command(session, f"/queue {self.text_collection} delete 9")
            await self.command(session, f"/queue {self.text_collection} move 1 before nope")
            await self.command(session, f"/queue {self.text_collection} edit 1")
            self.assertEqual(
                self.pending_texts(session), ["first"])

        self.run_queue_scenario(script)
        rendered = self.output.getvalue()
        self.assertIn("Queued text ID 9 is no longer pending.", self.errors.getvalue())
        self.assertIn(
            "usage: /queue [texts | txt | images | img | audio | media] "
            "[delete ID | move ID before OTHER_ID | move ID end | edit ID TEXT]", self.errors.getvalue())
        # Nothing changed, so no listing was re-printed either.
        self.assertNotIn("Queued texts (send order):", rendered)

    def test_queue_images_delete_and_move_keep_the_status_count(self):
        async def script(session):
            staged = terminal_frontend._queued_inputs.staged_media
            for name in ["a.png", "b.png", "c.png"]:
                terminal_frontend._queued_inputs.stage_media(types.SimpleNamespace(
                    path=f"/tmp/{name}", media_type="image/png",
                    byte_size=len(name)))
            await self.command(session, f"/queue {self.image_collection} delete 1")
            self.assertEqual([entry.attachment.path for entry in staged],
                             ["/tmp/b.png", "/tmp/c.png"])
            self.assertEqual(
                terminal_frontend._terminal_activity.queued_images, 2)
            await self.command(session, f"/queue {self.image_collection} move 3 before 2")
            self.assertEqual([entry.attachment.path for entry in staged],
                             ["/tmp/c.png", "/tmp/b.png"])

        self.run_queue_scenario(script)
        rendered = self.output.getvalue()
        self.assertIn("[id 3] /tmp/c.png (image/png, 5 bytes)", rendered)
        self.assertIn("[id 2] /tmp/b.png (image/png, 5 bytes)", rendered)

    def test_queue_images_edit_is_refused_with_guidance(self):
        async def script(session):
            await self.command(session, f"/queue {self.image_collection} edit 1 x.png")

        self.run_queue_scenario(script)
        rendered = self.errors.getvalue()
        self.assertIn(
            "A staged image cannot be edited; delete it and stage another "
            "with /image PATH.", rendered)

    def test_queue_images_rejects_missing_ids(self):
        async def script(session):
            await self.command(session, f"/queue {self.image_collection} delete 3")

        self.run_queue_scenario(script)
        self.assertIn("Staged image ID 3 is no longer pending.", self.errors.getvalue())

    def test_oversized_queue_id_does_not_kill_input(self):
        async def script(session):
            await self.enqueue(session, "first")
            await self.command(session, f"/queue {self.text_collection} delete " + "9" * 5000)
            await self.command(session, f"/queue {self.text_collection}")
            self.assertEqual(self.pending_texts(session), ["first"])

        self.run_queue_scenario(script)
        self.assertIn("[id 1] first", self.output.getvalue())

    def test_stale_text_ids_never_target_surviving_submissions(self):
        async def script(session):
            await self.enqueue(session, "A")
            await self.enqueue(session, "B")
            await self.command(session, f"/queue {self.text_collection}")
            self.assertEqual(await session.user_messages.get(), "A")
            for command in [
                    f"/queue {self.text_collection} delete 1",
                    f"/queue {self.text_collection} edit 1 wrong",
                    f"/queue {self.text_collection} move 1 end",
                    f"/queue {self.text_collection} move 2 before 1"]:
                await self.command(session, command)
                self.assertEqual(self.pending_texts(session), ["B"])
            await self.enqueue(session, "A")
            await self.command(session, f"/queue {self.text_collection} delete 1")
            self.assertEqual(self.pending_texts(session), ["B", "A"])
            await self.command(session, f"/queue {self.text_collection} delete 2")
            self.assertEqual(self.pending_texts(session), ["A"])
            self.assertEqual(session.user_messages.pending_entries()[0].id, 3)

        self.run_queue_scenario(script)
        self.assertIn("Queued text ID 1 is no longer pending.",
                      self.errors.getvalue())

    def test_stale_image_ids_cannot_target_new_staging(self):
        async def script(session):
            owner = terminal_frontend._queued_inputs
            image = types.SimpleNamespace(
                path="/tmp/same.png", media_type="image/png", byte_size=1)
            owner.stage_media(image)
            owner.stage_media(image)
            await self.command(session, f"/queue {self.image_collection}")
            self.assertEqual([entry.id for entry in owner.staged_media], [1, 2])
            owner.staged_media.clear()
            owner.stage_media(image)
            for command in [
                    f"/queue {self.image_collection} delete 1",
                    f"/queue {self.image_collection} move 2 end",
                    f"/queue {self.image_collection} move 3 before 1"]:
                await self.command(session, command)
                self.assertEqual([entry.id for entry in owner.staged_media], [3])
            owner.reset(session)
            owner.stage_media(image)
            await self.command(session, f"/queue {self.image_collection} delete 3")
            self.assertEqual([entry.id for entry in owner.staged_media], [4])

        self.run_queue_scenario(script)
        self.assertIn("Staged image ID 1 is no longer pending.",
                      self.errors.getvalue())

    def test_id_moves_preserve_identity_and_reject_position_syntax(self):
        async def script(session):
            for text in ["A", "B", "C"]:
                await self.enqueue(session, text)
            await self.command(session, f"/queue {self.text_collection} move 3 before 1")
            await self.command(session, f"/queue {self.text_collection} edit 3 replacement")
            await self.command(session, f"/queue {self.text_collection} move 3 before 3")
            await self.command(session, f"/queue {self.text_collection} move 1 2")
            self.assertEqual(self.pending_texts(session),
                             ["replacement", "A", "B"])
            self.assertEqual([entry.id for entry in
                              session.user_messages.pending_entries()], [3, 1, 2])
            owner = terminal_frontend._queued_inputs
            for name in ["A", "B", "C"]:
                owner.stage_media(types.SimpleNamespace(
                    path=name, media_type="image/png", byte_size=1))
            await self.command(session, f"/queue {self.image_collection} move 1 end")
            await self.command(session, f"/queue {self.image_collection} move 2 before 2")
            await self.command(session, f"/queue {self.image_collection} move 2 before 99")
            await self.command(session, f"/queue {self.image_collection} move 1 2")
            self.assertEqual([entry.id for entry in owner.staged_media], [2, 3, 1])

        self.run_queue_scenario(script)

    def test_queue_view_is_released_after_abnormal_frontend_exit(self):
        from loki_agent.credentials import CredentialStore
        from test_loki_tool_loop import ScriptedInputSession

        class FailingInput(ScriptedInputSession):
            async def get(inner):
                self.assertIs(terminal_frontend._queued_inputs.session, inner)
                terminal_frontend._queued_inputs.staged_media.append(object())
                raise RuntimeError("input failed")

        async def scenario():
            input_owner = FailingInput([])
            with mock.patch.object(loki, "CREDENTIALS", CredentialStore({})), \
                    mock.patch.object(terminal_frontend, "input_session",
                                      return_value=input_owner), \
                    mock.patch.object(terminal_frontend, "new_chat_log_path",
                                      return_value=os.path.join(self.root, "chat.json")), \
                    mock.patch.object(terminal_frontend,
                                      "restore_output_area_after_input"), \
                    contextlib.redirect_stdout(self.output), \
                    contextlib.redirect_stderr(io.StringIO()):
                try:
                    with self.assertRaisesRegex(RuntimeError, "input failed"):
                        await terminal_frontend.async_main([], settings.Settings())
                    self.assertIsNone(terminal_frontend._queued_inputs.session)
                    self.assertEqual(terminal_frontend._queued_inputs.staged_media, [])
                finally:
                    await self.session.close_state()
            with self.assertRaises(ValueError):
                self.session.response_headers.snapshot()

        asyncio.run(scenario())


class ImmediateQueueAliasTests(ImmediateQueueTests):
    text_collection = "txt"
    image_collection = "img"


if __name__ == "__main__":
    unittest.main()
