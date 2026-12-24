"""Shared command grammar does not give ACP the terminal's immediate delivery."""

import asyncio
import unittest

from loki_agent import acp_commands, acps, command_deliveries, terminal_frontend
from loki_agent.acp_worker import Worker
from loki_agent.sessions import Session


class ClassifyTests(unittest.TestCase):
    def test_terminal_monitor_arguments(self):
        # Invalid /ps and /queue arguments still go to their handlers. Account
        # reads keep their flags; only the interactive forms need the reader.
        for name, arguments in {
            'ps': ['', 'all', 'stop 1', 'kill 1', 'bad argument'],
            'todo': ['', 'clear', '--json'],
            'status': ['', '--json', 'all', 'all --json', '--json all', 'save'],
            'account': ['usage', 'usage --json', 'resets'],
            'queue': ['', 'texts', 'images', 'txt', 'img', 'txt delete 1',
                      'img move 1 end', 'txt edit 1 txt  img', 'bogus future-subcommand'],
        }.items():
            for argument in arguments:
                for text in [f'/{name} {argument}'.rstrip(), f'  /{name}  {argument}  ']:
                    with self.subTest(text=text):
                        parsed = command_deliveries.slash_command(text)
                        self.assertTrue(command_deliveries.terminal_immediate(parsed, terminal_frontend._IMMEDIATE_HANDLERS))
                        self.assertEqual((parsed.name, parsed.argument), (name, argument))

    def test_non_monitor_input_is_not_intercepted(self):
        for text in ['', 'prompt text', '!ls', '/model', '/thinking high', '/pwd', '/cd /tmp',
                     '/image /tmp/x.png', '/quit', '/status9', '//status', '/status foo',
                     '/status --json --json', '/statusx', '/status save extra', '/STATUS',
                     '/account', '/account --json', '/account usage reset', '/account usage reset --json',
                     '/accountx', '/ps/file.py', '/ps-extra', '/PS', '/ps\t1', '/psx',
                     '/todos', '/todo/file', '/todo-extra', '/TODO', '/queuex', '/queue/file', '/QUEUE']:
            with self.subTest(text=text):
                self.assertFalse(terminal_frontend._submit_immediate(text))

    def test_attachment_operand_is_everything_after_one_separator(self):
        for path in ['foo bar', r'C:\work\screen shot.png', ' "screen shot.png" ', "'quote", ' ', '', 'first\nsecond']:
            for kind in ['image', 'audio']:
                for separator in [' ', '\t']:
                    text = f'  /{kind}{separator}{path}'
                    with self.subTest(text=text):
                        parsed = command_deliveries.slash_command(text)
                        self.assertEqual((parsed.name, parsed.argument), (kind, path))
                        self.assertEqual(acp_commands.parse(text), parsed)

    def test_local_command_boundaries(self):
        for text in ['/compactness', '/image/foo', '/audio-file', '/thinking\thigh', '/trace\tthinking off', '/cd\there']:
            with self.subTest(text=text):
                self.assertIsNone(acp_commands.parse(text))
        for name in ['model', 'compact']:
            parsed = command_deliveries.slash_command(f'  /{name}\t argument  ')
            self.assertEqual((parsed.name, parsed.argument), (name, 'argument'))

    def test_acp_rejects_overlapping_commands_without_changing_the_turn(self):
        # The terminal's immediate classification does not alter ACP admission.
        async def scenario():
            session = Session()
            self.addCleanup(session.response_headers.close)
            worker = Worker(session, lambda message: None)
            worker.cancel_event.set()
            turn = asyncio.create_task(asyncio.Event().wait())
            worker._prompt_task = turn
            try:
                for text in ["/status", "/status save", "/account usage"]:
                    with self.subTest(text=text), self.assertRaisesRegex(
                            acps.TransportError, "a prompt is already running"):
                        worker._prepare_prompt({
                            "prompt": [{"type": "text", "text": text}]})
                    self.assertFalse(turn.done())
                    self.assertTrue(worker.cancel_event.is_set())
                    self.assertEqual(session.transcript_items, [])
            finally:
                turn.cancel()
                await asyncio.gather(turn, return_exceptions=True)

        asyncio.run(scenario())


if __name__ == "__main__":
    unittest.main()
