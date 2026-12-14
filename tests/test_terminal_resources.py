"""The same terminal ownership contracts against each host's native backend."""

import asyncio
import contextlib
import copy
import os
import unittest
from unittest import mock

from loki_agent import settings, terminals
from terminal_resource_fixtures import ModeEnvironment, ReaderEnvironment
from process_lifecycle_fixtures import observe_fixture


class TerminalModeOwnershipTests(unittest.TestCase):
    def test_output_lifetime_survives_inner_input_mode_exit(self):
        with ModeEnvironment().installed() as environment:
            with terminals.terminal_output_mode():
                outer_state = copy.deepcopy(environment.state)
                with terminals.TerminalMode(123, enabled=True):
                    self.assertNotEqual(environment.state, outer_state)
                self.assertEqual(environment.state, outer_state)
            self.assertEqual(environment.state, environment.initial)

    def test_normal_exit_restores_every_changed_setting(self):
        with ModeEnvironment().installed() as environment:
            mode = terminals.TerminalMode(123, enabled=True)
            with mode:
                self.assertNotEqual(environment.state, environment.initial)
            self.assertEqual(environment.state, environment.initial)
            writes = list(environment.writes)
            mode.restore()
            self.assertEqual(environment.writes, writes)

    def test_partial_setup_rolls_back_at_each_native_setter(self):
        with ModeEnvironment().installed() as environment:
            for key in environment.initial:
                for position in ['before', 'after', 'reported']:
                    with self.subTest(setting=key, failure=position):
                        mode = terminals.TerminalMode(123, enabled=True)
                        environment.failures.add((key, 'setup', position))
                        try:
                            with self.assertRaises(OSError):
                                mode.__enter__()
                            self.assertEqual(environment.state, environment.initial)
                        finally:
                            environment.failures.clear()
                            mode.restore()

    def test_failed_restore_keeps_ownership_and_restores_other_settings(self):
        with ModeEnvironment().installed() as environment:
            for key in environment.initial:
                with self.subTest(setting=key):
                    mode = terminals.TerminalMode(123, enabled=True)
                    mode.__enter__()
                    environment.failures.add((key, 'restore', 'before'))
                    try:
                        with self.assertRaises(OSError):
                            mode.restore()
                        for other in environment.initial:
                            if other != key:
                                self.assertEqual(environment.state[other], environment.initial[other])
                    finally:
                        environment.failures.clear()
                        mode.restore()
                    self.assertEqual(environment.state, environment.initial)
                    writes = list(environment.writes)
                    mode.restore()
                    self.assertEqual(environment.writes, writes)

    def test_all_restore_failures_are_attempted_and_remain_visible(self):
        with ModeEnvironment().installed() as environment:
            mode = terminals.TerminalMode(123, enabled=True)
            mode.__enter__()
            environment.failures.update((key, 'restore', 'before') for key in environment.initial)
            try:
                with self.assertRaises(OSError) as caught:
                    mode.restore()
                messages = []
                error = caught.exception
                while error is not None:
                    messages.append(str(error))
                    error = error.__context__
                for key in environment.initial:
                    self.assertIn(f'injected {key} restore', messages)
            finally:
                environment.failures.clear()
                mode.restore()
            self.assertEqual(environment.state, environment.initial)

    def test_rollback_failure_keeps_the_original_error_and_can_be_retried(self):
        with ModeEnvironment().installed() as environment:
            key = next(iter(environment.initial))
            mode = terminals.TerminalMode(123, enabled=True)
            environment.failures.update(((key, 'setup', 'after'), (key, 'restore', 'before')))
            try:
                with self.assertRaises(OSError) as caught:
                    mode.__enter__()
                self.assertIsInstance(caught.exception.__context__, OSError)
            finally:
                environment.failures.clear()
                mode.restore()
            self.assertEqual(environment.state, environment.initial)


class ByteReaderOwnershipTests(unittest.IsolatedAsyncioTestCase):
    async def assert_reusable(self, environment):
        retained_events = set(environment.events)
        reader = terminals.AsyncByteReader(environment.read_fd)
        async with reader:
            os.write(environment.write_fd, b'usable')
            self.assertEqual(await reader.read(), b'usable')
        if os.name == 'posix':
            environment.assert_released(self)
        else:
            # A prior injected close refusal belongs to the fixture's known-
            # live backstop, not to this new input-reader generation.
            self.assertEqual(environment.events, retained_events)
            self.assertTrue(all(not thread.is_alive() for thread, _ in environment.threads))

    async def test_success_and_repeated_cleanup_preserve_borrowed_input(self):
        with ReaderEnvironment(asyncio.get_running_loop()).installed() as environment:
            reader = terminals.AsyncByteReader(environment.read_fd)
            await reader.__aenter__()
            await reader.__aexit__(None, None, None)
            await reader.__aexit__(None, None, None)
            environment.assert_released(self)
            await self.assert_reusable(environment)

    async def test_failed_start_releases_acquired_resources(self):
        with ReaderEnvironment(asyncio.get_running_loop()).installed() as environment:
            for stage in environment.acquisitions:
                with self.subTest(stage=stage):
                    reader = terminals.AsyncByteReader(environment.read_fd)
                    environment.failures.add(stage)
                    try:
                        with self.assertRaises((OSError, RuntimeError)):
                            await reader.__aenter__()
                        environment.assert_released(self)
                    finally:
                        environment.failures.clear()
                        await reader.__aexit__(None, None, None)
                    await self.assert_reusable(environment)

    async def test_failed_start_with_failed_rollback_retains_ownership_for_retry(self):
        with ReaderEnvironment(asyncio.get_running_loop()).installed() as environment:
            reader = terminals.AsyncByteReader(environment.read_fd)
            environment.exit_gate.clear()
            environment.failures.update((environment.acquisitions[-1], environment.releases[0]))
            try:
                with self.assertRaises((OSError, RuntimeError)) as caught:
                    await reader.__aenter__()
                self.assertIsNotNone(caught.exception.__context__)
            finally:
                environment.failures.clear()
                environment.exit_gate.set()
                await reader.__aexit__(None, None, None)
            environment.assert_released(self)
            await self.assert_reusable(environment)

    async def test_failed_cleanup_reports_error_and_preserves_borrowed_input(self):
        with ReaderEnvironment(asyncio.get_running_loop()).installed() as environment:
            for stage in environment.releases:
                with self.subTest(stage=stage):
                    reader = terminals.AsyncByteReader(environment.read_fd)
                    await reader.__aenter__()
                    if stage in ['stop', 'signal']:
                        environment.exit_gate.clear()
                    environment.failures.add(stage)
                    retained_events = None
                    try:
                        with self.assertRaises((OSError, RuntimeError)):
                            await reader.__aexit__(None, None, None)
                        environment.assert_borrowed(self)
                        if stage == 'close' and os.name != 'posix':
                            retained_events = set(environment.events)
                            self.assertTrue(retained_events)
                            self.assertIsNone(reader._windows_reader)
                            self.assertTrue(all(not thread.is_alive() for thread, _ in environment.threads))
                        if stage == environment.releases[0]:
                            if os.name == 'posix':
                                self.assertTrue(environment.registered)
                                with mock.patch.object(terminals.os, 'read', return_value=b'late') as read:
                                    reader._on_readable()
                                read.assert_not_called()
                            else:
                                self.assertTrue(environment.events)
                                self.assertTrue(any(thread.is_alive() for thread, _ in environment.threads))
                                source = reader._windows_reader
                                source._post(b'late')
                            await asyncio.sleep(0)
                            self.assertTrue(reader.queue.empty())
                    finally:
                        environment.failures.clear()
                        environment.exit_gate.set()
                        await reader.__aexit__(None, None, None)
                    if retained_events is None:
                        environment.assert_released(self)
                    else:
                        # The production closer must not retry an uncertain
                        # numeric handle after its fault has been removed.
                        self.assertEqual(environment.events, retained_events)
                    await self.assert_reusable(environment)
        if os.name != 'posix':
            self.assertFalse(environment.events)  # Explicit fixture backstop ran last.


class FrontendTerminalOwnershipTests(unittest.IsolatedAsyncioTestCase):
    async def test_output_mode_encloses_overlay_setup_and_teardown(self):
        from loki_agent import terminal_frontend as frontend

        for fails in [False, True]:
            with self.subTest(frontend_failure=fails):
                actions = []
                mode = mock.MagicMock()
                mode.__enter__.side_effect = lambda: actions.append('output enter')
                mode.__exit__.side_effect = lambda *args: actions.append('output exit')

                async def run(args, configuration):
                    actions.append('run')
                    if fails:
                        raise OSError('frontend failed')
                    return 0

                with contextlib.ExitStack() as stack:
                    stack.enter_context(mock.patch.object(frontend.signal, 'signal'))
                    if hasattr(frontend.signal, 'pthread_sigmask'):
                        stack.enter_context(mock.patch.object(frontend.signal, 'pthread_sigmask'))
                    stack.enter_context(mock.patch.object(
                        settings, 'load_settings', new=mock.AsyncMock(return_value=settings.Settings())))
                    stack.enter_context(mock.patch.object(frontend, 'configure_tool_hook_pipeline'))
                    stack.enter_context(mock.patch.object(frontend, 'terminal_output_mode', return_value=mode))
                    stack.enter_context(mock.patch.object(frontend, 'current_chat_log_path', return_value=None))
                    stack.enter_context(mock.patch.object(
                        frontend, 'current_session', return_value=mock.Mock(job_manager=None, credential_authority=None)))
                    stack.enter_context(mock.patch.object(
                        frontend, 'initialize_terminal_overlay',
                        side_effect=lambda *args: actions.append('overlay enter')))
                    stack.enter_context(mock.patch.object(
                        frontend, 'restore_terminal_overlay',
                        side_effect=lambda *args: actions.append('overlay exit')))
                    stack.enter_context(mock.patch.object(frontend, 'async_main', new=run))
                    if fails:
                        with self.assertRaisesRegex(OSError, 'frontend failed'):
                            await frontend._run_frontend([])
                    else:
                        self.assertEqual(await frontend._run_frontend([]), 0)
                self.assertEqual(actions, ['output enter', 'overlay enter', 'run', 'overlay exit', 'output exit'])


class InputSessionOwnershipTests(unittest.IsolatedAsyncioTestCase):
    async def test_failure_paths_restore_independent_resources_and_retry_only_pending_ones(self):
        cases = (
            ('mode_enter',), ('reader_enter',), ('producer_create',),
            ('producer_exit',), ('reader_exit',), ('mode_exit',),
            ('reader_exit', 'mode_exit'), ('reader_enter', 'mode_exit'),
            ('producer_exit', 'reader_exit', 'mode_exit'),
        )
        for failures in cases:
            with self.subTest(failures=failures):
                faults = set(failures)
                active = set()
                actions = []
                started = asyncio.Event()
                rejected_coroutines = []

                def step(resource, entering):
                    action = resource + ('_enter' if entering else '_exit')
                    actions.append(action)
                    if entering:
                        active.add(resource)
                    if action in faults:
                        raise RuntimeError('injected ' + action)
                    if not entering:
                        active.discard(resource)

                mode = mock.MagicMock()
                mode.__enter__.side_effect = lambda: step('mode', True)
                mode.__exit__.side_effect = lambda *args: step('mode', False)
                reader = mock.Mock()
                reader.__aenter__ = mock.AsyncMock(side_effect=lambda: step('reader', True))
                reader.__aexit__ = mock.AsyncMock(side_effect=lambda *args: step('reader', False))

                async def produce():
                    active.add('producer')
                    started.set()
                    try:
                        await asyncio.Future()
                    finally:
                        active.discard('producer')
                        actions.append('producer_exit')
                        if 'producer_exit' in faults:
                            raise RuntimeError('injected producer_exit')

                def reject_task(coroutine):
                    rejected_coroutines.append(coroutine)
                    raise RuntimeError('injected producer_create')

                session = terminals.InputSession(fd=123)
                session.interactive = True
                session.reader = reader
                session._produce = produce
                with mock.patch.object(terminals, 'TerminalMode', return_value=mode):
                    if any(name.endswith('_enter') for name in faults):
                        with self.assertRaisesRegex(RuntimeError, 'injected'):
                            await session.__aenter__()
                    elif 'producer_create' in faults:
                        with (
                            mock.patch.object(terminals.asyncio, 'create_task', side_effect=reject_task),
                            self.assertRaisesRegex(RuntimeError, 'producer_create'),
                        ):
                            await session.__aenter__()
                        self.assertTrue(all(coro.cr_frame is None for coro in rejected_coroutines))
                    else:
                        await session.__aenter__()
                        await observe_fixture(started.wait(), session._producer)
                        with self.assertRaisesRegex(RuntimeError, 'injected'):
                            await session.__aexit__(None, None, None)
                    expected = {name.removesuffix('_exit') for name in faults if name in ['reader_exit', 'mode_exit']}
                    self.assertEqual(active, expected)
                    if 'reader_exit' in actions and 'mode_exit' in actions:
                        self.assertLess(actions.index('reader_exit'), actions.index('mode_exit'))
                    faults.clear()
                    previous = len(actions)
                    await session.__aexit__(None, None, None)
                    expected_actions = [name + '_exit' for name in ['reader', 'mode'] if name in expected]
                    self.assertEqual(actions[previous:], expected_actions)
                    self.assertFalse(active)
                    previous = list(actions)
                    await session.__aexit__(None, None, None)
                    self.assertEqual(actions, previous)

    async def test_deferred_session_keeps_startup_modals_from_starting_producer(self):
        with ReaderEnvironment(asyncio.get_running_loop()).installed() as environment:
            session = terminals.InputSession(fd=environment.read_fd, autostart=False)
            started = asyncio.Event()

            async def produce():
                started.set()
                await asyncio.Future()

            session._produce = produce
            with mock.patch.object(
                    terminals, 'get_input_async', new=mock.AsyncMock(return_value='yes')):
                async with session:
                    self.assertTrue(session._reader_entered)
                    self.assertIsNone(session._producer)
                    for fails in [False, True]:
                        try:
                            async with session.modal() as modal:
                                self.assertEqual(await modal.prompt('Confirm: '), 'yes')
                                if fails:
                                    raise ValueError('cancel startup dialog')
                        except ValueError:
                            pass
                        await asyncio.sleep(0)
                        self.assertFalse(started.is_set())
                        self.assertIsNone(session._producer)
                    await session.start()
                    await observe_fixture(started.wait(), session._producer)
                    producer = session._producer
                    await session.start()
                    self.assertIs(session._producer, producer)
                    started.clear()
                    async with session.modal():
                        self.assertIsNone(session._producer)
                    await observe_fixture(started.wait(), session._producer)
                    self.assertIsNot(session._producer, producer)
            environment.assert_released(self)
            self.assertIsNone(session._producer)

    async def test_deferred_start_failure_closes_rejected_coroutine_and_resources(self):
        with ReaderEnvironment(asyncio.get_running_loop()).installed() as environment:
            session = terminals.InputSession(fd=environment.read_fd, autostart=False)
            rejected = []

            def reject(coroutine):
                rejected.append(coroutine)
                raise RuntimeError('producer creation failed')

            with self.assertRaisesRegex(RuntimeError, 'producer creation failed'):
                async with session:
                    with mock.patch.object(terminals.asyncio, 'create_task', side_effect=reject):
                        await session.start()
            self.assertTrue(all(coro.cr_frame is None for coro in rejected))
            environment.assert_released(self)

    async def test_body_cancellation_closes_the_input_session(self):
        for autostart in [False, True]:
            with self.subTest(autostart=autostart), ReaderEnvironment(
                    asyncio.get_running_loop()).installed() as environment:
                session = terminals.InputSession(fd=environment.read_fd, autostart=autostart)
                session.interactive = False
                entered = asyncio.Event()

                async def run():
                    async with session:
                        entered.set()
                        await asyncio.Future()

                task = asyncio.create_task(run())
                await observe_fixture(entered.wait(), task)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                environment.assert_released(self)
                self.assertIsNone(session._producer)
                await session.__aexit__(None, None, None)


class KeyReaderOwnershipTests(unittest.IsolatedAsyncioTestCase):
    async def test_resize_setup_failure_unwinds_real_byte_reader(self):
        loop = asyncio.get_running_loop()
        with ReaderEnvironment(loop).installed() as environment:
            reader = terminals.AsyncKeyReader(environment.read_fd, watch_resize=True, output_fd=1)
            operation = 'add_signal_handler' if os.name == 'posix' else 'call_later'
            install = getattr(loop, operation)

            def fail_resize(value, callback, *args, **kwargs):
                if callback in [reader._on_resize, reader._poll_resize]:
                    raise OSError('resize installation failed')
                return install(value, callback, *args, **kwargs)

            with (
                mock.patch.object(terminals.os, 'get_terminal_size', return_value=os.terminal_size((80, 24))),
                mock.patch.object(loop, operation, side_effect=fail_resize),
                self.assertRaisesRegex(OSError, 'resize installation failed'),
            ):
                await reader.__aenter__()
            environment.assert_released(self)
            await reader.__aexit__(None, None, None)

    async def test_failed_resize_removal_still_closes_input_and_can_be_retried(self):
        loop = asyncio.get_running_loop()
        with (
            ReaderEnvironment(loop).installed() as environment,
            mock.patch.object(terminals.os, 'get_terminal_size', return_value=os.terminal_size((80, 24))),
        ):
            reader = terminals.AsyncKeyReader(environment.read_fd, watch_resize=True, output_fd=1)
            await reader.__aenter__()
            if os.name == 'posix':
                fault = mock.patch.object(loop, 'remove_signal_handler', side_effect=OSError('remove watcher'))
            else:
                timer = reader._resize_timer
                cancel = type(timer).cancel

                def fail_cancel(handle):
                    if handle is timer:
                        raise OSError('remove watcher')
                    return cancel(handle)

                fault = mock.patch.object(type(timer), 'cancel', new=fail_cancel)
            try:
                loop.call_soon(reader._on_resize)
                with fault, self.assertRaisesRegex(OSError, 'remove watcher'):
                    await reader.__aexit__(None, None, None)
                environment.assert_released(self)
                await asyncio.sleep(0)
                self.assertFalse(reader.pending)
                self.assertTrue(reader.byte_reader.queue.empty())
            finally:
                await reader.__aexit__(None, None, None)
            self.assertIsNone(reader.loop)

    async def test_failed_reader_shutdown_remains_owned_by_key_reader(self):
        loop = asyncio.get_running_loop()
        with ReaderEnvironment(loop).installed() as environment:
            reader = terminals.AsyncKeyReader(environment.read_fd)
            await reader.__aenter__()
            environment.exit_gate.clear()
            environment.failures.add(environment.releases[0])
            try:
                with self.assertRaises((OSError, RuntimeError)):
                    await reader.__aexit__(None, None, None)
            finally:
                environment.failures.clear()
                environment.exit_gate.set()
                await reader.__aexit__(None, None, None)
            environment.assert_released(self)
