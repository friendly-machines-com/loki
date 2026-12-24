"""The Ask tool's terminal surface: parsing, dialog, and turn wiring.

The ACP leg (worker -> front -> client elicitation) lives in test_acps; here
the same outcome contract is produced by the TUI dialog on the modal input
path shared with /model and /account.
"""

import asyncio
import contextlib
import io
import types
import unittest
from unittest import mock

from process_lifecycle_fixtures import running_fixture_task
from terminal_input_fixtures import PromptKeyboard
from loki_agent import formats, loki, protocols, terminal_frontend, terminals
from loki_agent.sessions import Session
from loki_agent import connections, tool_contracts


class RecordingTerminal:
    def __init__(self):
        self.written = []

    def write_text(self, text, multiline=False, file=None):
        self.written.append(text)


class DialogSession:
    """Just the modal surface run_ask_dialog_async touches."""

    def __init__(self, replies, *, interactive=True):
        self.replies = list(replies)
        self.prompts = []
        self.interactive = interactive
        self.reader = types.SimpleNamespace(
            cancel_event=asyncio.Event())

    @contextlib.asynccontextmanager
    async def modal(self):
        yield self

    async def prompt(self, prompt_text='User: ', history=None, *,
                     initial_text=''):
        self.prompts.append(prompt_text)
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply


def options():
    return [("Local", "on disk"), ("Remote", "S3\nin the cloud")]


class ParseAskAnswerTests(unittest.TestCase):
    labels = ["a", "b", "c"]

    def test_a_number_picks_its_label(self):
        self.assertEqual(
            terminal_frontend.parse_ask_answer("2", self.labels),
            {"action": "answered", "answer": "b"})
        self.assertEqual(
            terminal_frontend.parse_ask_answer(" 3 ", self.labels),
            {"action": "answered", "answer": "c"})

    def test_other_text_is_the_user_s_own_answer(self):
        self.assertEqual(
            terminal_frontend.parse_ask_answer("via VPN", self.labels),
            {"action": "answered", "answer": "via VPN"})

    def test_empty_dismisses_and_d_declines(self):
        self.assertEqual(
            terminal_frontend.parse_ask_answer("", self.labels),
            {"action": "cancelled"})
        self.assertEqual(
            terminal_frontend.parse_ask_answer("   ", self.labels),
            {"action": "cancelled"})
        self.assertEqual(
            terminal_frontend.parse_ask_answer("d", self.labels),
            {"action": "declined"})
        self.assertEqual(
            terminal_frontend.parse_ask_answer("D", self.labels),
            {"action": "declined"})

    def test_malformed_choices_re_prompt(self):
        for text in ["0", "4", "-1", "1,1", "1,2"]:
            with self.subTest(text=text):
                self.assertIsNone(
                    terminal_frontend.parse_ask_answer(text, self.labels))

    def test_space_separated_numbers_are_custom_text(self):
        # Only comma-separated numbers count as picks; anything else is the
        # user's own wording, so "1 2" is answered verbatim.
        self.assertEqual(
            terminal_frontend.parse_ask_answer("1 2", self.labels),
            {"action": "answered", "answer": "1 2"})

    def test_multi_select_collects_numbers_in_answer_order(self):
        self.assertEqual(
            terminal_frontend.parse_ask_answer(
                "1,3", self.labels, multi_select=True),
            {"action": "answered", "answer": ["a", "c"]})
        self.assertEqual(
            terminal_frontend.parse_ask_answer(
                "3,1", self.labels, multi_select=True),
            {"action": "answered", "answer": ["c", "a"]})
        self.assertEqual(
            terminal_frontend.parse_ask_answer(
                "2", self.labels, multi_select=True),
            {"action": "answered", "answer": ["b"]})

    def test_multi_select_custom_text_is_a_single_element_answer(self):
        self.assertEqual(
            terminal_frontend.parse_ask_answer(
                "maybe later", self.labels, multi_select=True),
            {"action": "answered", "answer": ["maybe later"]})

    def test_multi_select_repeats_and_outliers_re_prompt(self):
        for text in ["1,1", "0", "9"]:
            with self.subTest(text=text):
                self.assertIsNone(terminal_frontend.parse_ask_answer(
                    text, self.labels, multi_select=True))

    def test_stray_commas_do_not_turn_a_pick_into_text(self):
        self.assertEqual(
            terminal_frontend.parse_ask_answer("1,", self.labels),
            {"action": "answered", "answer": "a"})
        self.assertEqual(
            terminal_frontend.parse_ask_answer(
                "1, 3,", self.labels, multi_select=True),
            {"action": "answered", "answer": ["a", "c"]})
        self.assertEqual(
            terminal_frontend.parse_ask_answer(",1,", self.labels),
            {"action": "answered", "answer": "a"})


class AskDialogTests(unittest.IsolatedAsyncioTestCase):
    async def _run(self, session, *, multi_select=False):
        terminal = RecordingTerminal()
        output = io.StringIO()
        with mock.patch.object(terminal_frontend, "terminal", terminal), \
                contextlib.redirect_stdout(output):
            outcome = await terminal_frontend.run_ask_dialog_async(
                session, session.reader.cancel_event, "Which storage?",
                options(), multi_select=multi_select)
        return outcome, terminal, output

    async def test_dialog_renders_question_options_and_descriptions(self):
        session = DialogSession(["2"])
        outcome, terminal, _ = await self._run(session)
        self.assertEqual(
            outcome, {"action": "answered", "answer": "Remote"})
        self.assertEqual(terminal.written[0], "Which storage?")
        self.assertIn("1. Local", terminal.written)
        self.assertIn("2. Remote", terminal.written)
        self.assertIn("   on disk", terminal.written)
        self.assertIn("   S3\n   in the cloud", terminal.written)

    async def test_multi_select_dialog_returns_the_picked_labels(self):
        session = DialogSession(["1,2"])
        outcome, _, _ = await self._run(session, multi_select=True)
        self.assertEqual(
            outcome, {"action": "answered", "answer": ["Local", "Remote"]})

    async def test_custom_text_decline_and_dismiss(self):
        for reply, expected in [
                ("via VPN", {"action": "answered", "answer": "via VPN"}),
                ("d", {"action": "declined"}),
                ("", {"action": "cancelled"})]:
            with self.subTest(reply=reply):
                outcome, _, _ = await self._run(DialogSession([reply]))
                self.assertEqual(outcome, expected)

    async def test_bad_choice_re_prompts_then_answers(self):
        session = DialogSession(["9", "1"])
        outcome, _, _ = await self._run(session)
        self.assertEqual(outcome, {"action": "answered", "answer": "Local"})
        # The invalid choice re-prompted before the valid one was accepted.
        self.assertEqual(len(session.prompts), 2)

    async def test_cancel_event_settles_the_open_question(self):
        session = DialogSession(["1"])
        session.reader.cancel_event.set()
        outcome, _, _ = await self._run(session)
        self.assertEqual(outcome, {"action": "cancelled"})

    async def test_ctrl_c_and_eof_dismiss_without_hanging_the_turn(self):
        for error in (KeyboardInterrupt(), EOFError()):
            with self.subTest(error=type(error).__name__):
                outcome, _, _ = await self._run(DialogSession([error]))
                self.assertEqual(outcome, {"action": "cancelled"})


class AskDraftTests(unittest.IsolatedAsyncioTestCase):
    async def test_ask_preserves_the_separate_normal_draft_and_cursor(self):
        cases = [
            ('2', {'action': 'answered', 'answer': 'Remote'}, False),
            ('via VPN', {'action': 'answered', 'answer': 'via VPN'}, False),
            ('d', {'action': 'declined'}, False),
            ('', {'action': 'cancelled'}, False),
            (None, {'action': 'cancelled'}, False),
            ('1,2', {'action': 'answered', 'answer': ['Local', 'Remote']}, True),
        ]
        draft = 'Keep this\n\u96ea draft'
        for reply, expected, multi_select in cases:
            with self.subTest(reply=reply), PromptKeyboard().installed() as keyboard:
                async with terminals.InputSession(fd=0) as session:
                    await keyboard.next_read(session._producer)
                    await keyboard.press(session._producer, 'PASTE_START')
                    await keyboard.press(session._producer, 'TEXT', draft)
                    await keyboard.press(session._producer, 'PASTE_END')
                    before = await keyboard.press(session._producer, 'CURSOR_LEFT')
                    session.user_messages.put_nowait('already queued')
                    async with running_fixture_task(terminal_frontend.run_ask_dialog_async(
                            session, keyboard.cancel_event, 'Which storage?', options(),
                            multi_select=multi_select)) as question:
                        _prompt, buffer_text, cursor = await keyboard.next_read(question)
                        self.assertEqual((buffer_text, cursor), ('', 0))
                        if reply is None:
                            keyboard.feed('CTRL_C')
                        else:
                            await keyboard.press(question, 'TEXT', reply)
                            keyboard.feed('ENTER')
                        self.assertEqual(await question, expected)
                    restored = await keyboard.next_read(session._producer)
                    self.assertEqual(restored, before)
                    self.assertEqual(keyboard.cancel_event.is_set(), reply is None)
                    self.assertEqual(session.user_messages.get_nowait(), 'already queued')
                    self.assertTrue(session.user_messages.empty())
                    await keyboard.press(session._producer, 'TEXT', '!')
                    keyboard.feed('ENTER')
                    await keyboard.next_read(session._producer)
                    self.assertEqual(
                        session.user_messages.get_nowait(), draft[:-1] + '!' + draft[-1:])

    async def test_retries_and_consecutive_questions_keep_the_normal_draft(self):
        with PromptKeyboard().installed() as keyboard:
            async with terminals.InputSession(fd=0) as session:
                await keyboard.next_read(session._producer)
                before = await keyboard.press(session._producer, 'TEXT', 'unfinished')
                for _ in range(2):
                    async with running_fixture_task(terminal_frontend.run_ask_dialog_async(
                            session, keyboard.cancel_event, 'Which storage?', options())) as question:
                        _prompt, buffer_text, cursor = await keyboard.next_read(question)
                        self.assertEqual((buffer_text, cursor), ('', 0))
                        await keyboard.press(question, 'TEXT', '99')
                        _prompt, buffer_text, cursor = await keyboard.press(question, 'ENTER')
                        self.assertEqual((buffer_text, cursor), ('', 0))
                        await keyboard.press(question, 'TEXT', '1')
                        keyboard.feed('ENTER')
                        self.assertEqual(await question, {'action': 'answered', 'answer': 'Local'})
                    self.assertEqual(await keyboard.next_read(session._producer), before)
                    self.assertTrue(session.user_messages.empty())

    async def test_cancelling_the_question_task_restores_the_normal_draft(self):
        with PromptKeyboard().installed() as keyboard:
            async with terminals.InputSession(fd=0) as session:
                await keyboard.next_read(session._producer)
                before = await keyboard.press(session._producer, 'TEXT', 'unfinished')
                async with running_fixture_task(terminal_frontend.run_ask_dialog_async(
                        session, keyboard.cancel_event, 'Which storage?', options())) as question:
                    await keyboard.next_read(question)
                    question.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await question
                self.assertEqual(await keyboard.next_read(session._producer), before)
                self.assertTrue(session.user_messages.empty())

    async def test_eof_dismisses_ask_and_preserves_normal_partial_input_semantics(self):
        with PromptKeyboard().installed() as keyboard:
            async with terminals.InputSession(fd=0) as session:
                await keyboard.next_read(session._producer)
                await keyboard.press(session._producer, 'TEXT', 'unfinished')
                async with running_fixture_task(terminal_frontend.run_ask_dialog_async(
                        session, keyboard.cancel_event, 'Which storage?', options())) as question:
                    await keyboard.next_read(question)
                    keyboard.feed('EOF')
                    self.assertEqual(await question, {'action': 'cancelled'})
                await session._producer
                self.assertEqual(session.user_messages.get_nowait(), 'unfinished')
                self.assertIsNone(session.user_messages.get_nowait())
                self.assertTrue(session.user_messages.empty())


class TerminalAskUserTests(unittest.IsolatedAsyncioTestCase):
    def test_noninteractive_sessions_get_no_seam(self):
        session = DialogSession([], interactive=False)
        self.assertIsNone(terminal_frontend.terminal_ask_user(session))

    async def test_the_seam_routes_through_the_dialog(self):
        session = DialogSession(["2"])
        ask_user = terminal_frontend.terminal_ask_user(session)
        with mock.patch.object(terminal_frontend, "terminal",
                               RecordingTerminal()), \
                contextlib.redirect_stdout(io.StringIO()):
            outcome = await ask_user(
                "Which storage?", [("Local", "on disk"), ("Remote", "S3")])
        self.assertEqual(outcome, {"action": "answered", "answer": "Remote"})


class PlanModeAdvertisementTests(unittest.TestCase):
    def test_ask_is_safe_in_plan_and_explore_modes(self):
        self.assertIn("Ask", loki.PLAN_TOOLS)
        self.assertIn("Ask", loki.EXPLORE_TOOLS)


class TurnAdvertisementTests(unittest.IsolatedAsyncioTestCase):
    """The turn advertises Ask exactly when it carries a working seam."""

    def setUp(self):
        self.session = Session(runtime_config=connections.make_runtime_config(
            "https://api.anthropic.com/v1", protocols.ANTHROPIC_MESSAGES,
            model="claude-opus-4-5"))
        self.addCleanup(self.session.response_headers.close)
        self.enterContext(mock.patch.object(loki, "_DEFAULT_SESSION", self.session))

    async def _turn(self, **kwargs):
        advertised = []

        async def completion(items, tools=None, *args, **kwargs):
            advertised.append(
                [tool["function"]["name"] for tool in tools])
            return formats.DecodedTurn(
                [formats.message_item("assistant", "answer")])

        with mock.patch.object(
                    loki, "async_chat_completion", completion), \
                mock.patch.object(terminal_frontend, "_terminal_agent_event"), \
                mock.patch.object(terminal_frontend.terminals,
                                  "redraw_status_bar"), \
                contextlib.redirect_stdout(io.StringIO()):
            await terminal_frontend.run_terminal_turn_async(self.session, cancel_event=asyncio.Event(), **kwargs)
        return advertised[0]

    async def test_no_seam_hides_ask(self):
        self.assertNotIn("Ask", await self._turn())

    async def test_a_seam_advertises_ask(self):
        async def ask_user(question, options, *, multi_select=False):
            return {"action": "cancelled"}

        self.assertIn("Ask", await self._turn(ask_user=ask_user))

    async def test_read_only_modes_advertise_ask_only_with_a_seam(self):
        async def ask_user(question, options, *, multi_select=False):
            return {"action": "cancelled"}

        for mode in ["explore", "plan"]:
            with self.subTest(mode=mode):
                self.session.agent_mode = mode
                self.assertNotIn("Ask", await self._turn())
                self.assertIn("Ask", await self._turn(ask_user=ask_user))


class LoopAdvertisementTests(unittest.IsolatedAsyncioTestCase):
    """run_tool_loop_async strips Ask for seam-less callers (subagents)."""

    def setUp(self):
        self.session = Session(runtime_config=connections.make_runtime_config(
            "https://api.anthropic.com/v1", protocols.ANTHROPIC_MESSAGES,
            model="claude-opus-4-5"))
        self.addCleanup(self.session.response_headers.close)
        self.enterContext(mock.patch.object(loki, "_DEFAULT_SESSION", self.session))

    async def _loop(self, **kwargs):
        advertised = []

        async def completion(items, *args, **kwargs):
            advertised.append(
                [tool["function"]["name"] for tool in kwargs["tools"]])
            return formats.DecodedTurn(
                [formats.message_item("assistant", "answer")])

        with mock.patch.object(loki, "async_chat_completion", completion), \
                contextlib.redirect_stdout(io.StringIO()):
            await loki.run_tool_loop_async(self.session, **kwargs)
        return advertised[0]

    async def test_no_seam_hides_ask(self):
        self.assertNotIn("Ask", await self._loop())

    async def test_a_seam_advertises_ask(self):
        async def ask_user(question, options, *, multi_select=False):
            return {"action": "cancelled"}

        self.assertIn("Ask", await self._loop(ask_user=ask_user))

    async def test_clarification_preserves_question_guard_in_every_mode(self):
        args = {
            "question": "Which storage?",
            "options": [{"label": "Local"}, {"label": "Remote"}],
        }
        for mode in ["normal", "explore", "plan"]:
            for question in [False, True]:
                with self.subTest(mode=mode, question=question):
                    self.session.agent_mode = mode
                    transcript = self.session.transcript_items = [formats.message_item(
                        "user", "Which storage is best?" if question else "Investigate storage")]
                    asker = mock.AsyncMock(return_value={
                        "action": "answered", "answer": "Local; go ahead"})
                    replies = [
                        [formats.tool_call_item("ask1", "Ask", args)],
                        [formats.message_item("assistant", "done")],
                    ]

                    async def chat(items, *, codex_turn_state):
                        return formats.DecodedTurn(replies.pop(0))

                    if question:
                        replies.insert(1, [
                            formats.tool_call_item("blocked-bash", "Bash", {"command": "exit 99"}),
                            formats.tool_call_item("blocked-edit", "Edit", {
                                "file_path": "unused", "old_string": "x", "new_string": "y"}),
                            formats.tool_call_item("blocked-write", "Write", {
                                "file_path": "unused", "content": "x"}),
                            formats.tool_call_item("blocked-todo", "TodoWrite", {"todos": []}),
                        ])

                    with contextlib.redirect_stdout(io.StringIO()):
                        await loki.run_tool_loop_async(
                            self.session, chat_fn=chat, ask_user=asker)
                    asker.assert_awaited_once()
                    self.assertIn("Local; go ahead", str(transcript))
                    if question:
                        self.assertGreaterEqual(
                            str(transcript).count("answering the user's question"), 4)


class AskHeaderTests(unittest.TestCase):
    """The tool's public contract is stated once and shared by every owner."""

    def _ask_definition(self):
        for tool in loki.TOOLS:
            if tool["function"]["name"] == tool_contracts.ASK_TOOL_NAME:
                return tool
        self.fail("Ask tool missing from the registry")

    def test_name_constant_and_registry_agree(self):
        self.assertIsInstance(tool_contracts.ASK_TOOL_NAME, str)
        self.assertIn(tool_contracts.ASK_TOOL_NAME, loki.TOOL_REGISTRY)
        self.assertIn(tool_contracts.ASK_TOOL_NAME, loki.PLAN_TOOLS)
        self.assertIn(tool_contracts.ASK_TOOL_NAME, loki.EXPLORE_TOOLS)

    def test_schema_bounds_come_from_the_shared_constants(self):
        parameters = self._ask_definition()["function"]["parameters"]
        properties = parameters["properties"]
        options = properties["options"]
        self.assertEqual(options["minItems"], tool_contracts.ASK_MIN_OPTIONS)
        self.assertEqual(options["maxItems"], tool_contracts.ASK_MAX_OPTIONS)
        self.assertEqual(
            properties["question"]["maxLength"], tool_contracts.ASK_MAX_QUESTION_CHARS)
        item = options["items"]["properties"]
        self.assertEqual(item["label"]["maxLength"], tool_contracts.ASK_MAX_LABEL_CHARS)
        self.assertEqual(
            item["description"]["maxLength"], tool_contracts.ASK_MAX_DESCRIPTION_CHARS)

    def test_without_ask_tool_removes_only_the_ask_tool(self):
        rest = tool_contracts.without_ask_tool(loki.TOOLS)
        names = [tool["function"]["name"] for tool in rest]
        self.assertNotIn(tool_contracts.ASK_TOOL_NAME, names)
        self.assertEqual(len(rest), len(loki.TOOLS) - 1)


class AskHandlerTests(unittest.IsolatedAsyncioTestCase):
    """Every Ask path carries its explicit outcome as well as rendered text."""

    async def _run(self, args, outcome):
        self.last = {}

        async def ask_user(question, options, *, multi_select=False):
            self.last = {
                "question": question, "options": options,
                "multi_select": multi_select}
            return outcome

        text = await loki._handle_ask_async(args, {"ask_user": ask_user})
        return text

    def _args(self, **over):
        args = {
            "question": "Which storage?",
            "options": [
                {"label": "Local", "description": "on disk"},
                {"label": "Remote"},
            ],
        }
        args.update(over)
        return args

    async def test_no_seam_answers_without_invoking_the_user(self):
        result = await loki._handle_ask_async(self._args(), None)
        self.assertFalse(result['ok'])
        self.assertIn('not available', result['content'])

    async def test_malformed_inputs_are_rejected_before_asking(self):
        cases = [
            ({}, "at least two options"),
            ({"question": "q?", "options": []}, "at least two options"),
            ({"question": "q?", "options": [{"label": "a"}]},
             "at least two options"),
            ({"question": "q?", "options": [{"label": "a"}, "Remote"]},
             "objects with a label"),
            ({"question": "q?", "options": [{"label": "a"}, {"label": 5}]},
             "nonempty strings"),
            ({"question": "q?", "options": [{"label": "a"}, {"label": "a"}]},
             "unique"),
            ({"question": "  ", "options": [{"label": "a"}, {"label": "b"}]},
             "nonempty question"),
        ]
        for args, pattern in cases:
            with self.subTest(args=args):
                called = []

                async def ask_user(question, options, *, multi_select=False):
                    called.append(question)

                result = await loki._handle_ask_async(args, {'ask_user': ask_user})
                self.assertFalse(result['ok'])
                self.assertIn(pattern, result['content'])
                self.assertEqual(called, [])

    async def test_answer_is_rendered_with_its_question_and_note(self):
        result = await self._run(
            self._args(),
            {'action': 'answered', 'answer': 'Remote', 'custom': 'via VPN'})
        self.assertTrue(result['ok'])
        text = result['content']
        self.assertIn('"Which storage?"', text)
        self.assertIn('"Remote"', text)
        self.assertIn("via VPN", text)
        self.assertEqual(self.last["options"], [
            ("Local", "on disk"), ("Remote", None)])
        self.assertFalse(self.last["multi_select"])

    async def test_decline_and_dismiss_are_distinct(self):
        declined = await self._run(self._args(), {'action': 'declined'})
        dismissed = await self._run(self._args(), {'action': 'cancelled'})
        self.assertTrue(declined['ok'])
        self.assertTrue(dismissed['ok'])
        self.assertIn('declined', declined['content'])
        self.assertIn('dismissed', dismissed['content'])

    async def test_multi_select_answer_is_rendered_as_a_quoted_list(self):
        result = await self._run(
            self._args(), {'action': 'answered', 'answer': ['Legs', 'Roof']})
        self.assertTrue(result['ok'])
        text = result['content']
        self.assertIn('"Legs"', text)
        self.assertIn('"Roof"', text)

    async def test_a_non_dict_outcome_is_a_delivery_failure(self):
        result = await self._run(self._args(), None)
        self.assertFalse(result['ok'])
        self.assertIn('could not be delivered', result['content'])


if __name__ == "__main__":
    unittest.main()
