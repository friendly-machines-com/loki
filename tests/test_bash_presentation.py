import asyncio
import contextlib
import copy
from functools import partial
import io
import json
import os
import pathlib
import sys
import tempfile
import types
import unittest
from unittest import mock
from config_fixtures import setUpModule  # noqa: F401 - unittest hook
from job_fixtures import job_manager
from process_lifecycle_fixtures import observe_fixture_state

from loki_agent import acp_events, formats, loki, process_outputs, protocols, savefiles
from loki_agent import settings, terminal_frontend, tool_runtime
from loki_agent import connections
from loki_agent import tool_contracts
from loki_agent import jobs as job_runtime


def preferences(show_stdout):
    return settings.Settings(terminal=settings.TerminalSettings(show_bash_stdout=show_stdout))


def process_event(stdout="stdout-secret", stderr="stderr-message", *, tail=False):
    output = process_outputs.ProcessOutput(
        "status: completed\nexit_code: 7", stdout, stderr, tail=tail)
    return {
        "type": "tool_result", "name": "Bash", "call_id": "bash-call",
        "content": output.render(), "is_error": False, "process_output": output.to_dict(),
    }


def transcript(event):
    call = formats.tool_call_item("bash-call", event["name"], {"command": "test-command"})
    return [
        formats.message_item("user", "run the command"),
        formats.model_response_event(formats.OPENAI_CHAT, [call]),
        formats.tool_result_for_call(
            call, event["content"], is_error=event["is_error"],
            process_output=event.get("process_output")),
    ]


def replay_text(events, show_stdout=None):
    blocks = savefiles.ResumeTranscriptRenderer(show_bash_stdout=show_stdout).presentation(events)
    return "".join(text for _kind, block in blocks for _segment, text in block)


class PresentationTests(unittest.TestCase):
    def test_all_model_schemas_allow_explicit_null_but_keep_timeout_optional(self):
        definition = loki.TOOL_REGISTRY["Bash"]["definition"]
        description = definition["function"]["description"]
        self.assertNotIn("null", description)
        self.assertNotIn("infinity", description)
        schemas = [
            definition["function"]["parameters"],
            formats.openai_tools_to_anthropic_tools([definition])[0]["input_schema"],
            formats.openai_tools_to_responses_tools([definition])[0]["parameters"],
            formats.openai_tools_to_responses_lite_tools([definition])[0]["tools"][0]["parameters"],
        ]
        for schema in schemas:
            with self.subTest(schema=schema):
                self.assertNotIn("timeout", schema["required"])
                for arguments in [{"command": "example"},
                                  {"command": "example", "timeout": None},
                                  {"command": "example", "timeout": 0},
                                  {"command": "example", "timeout": 1234}]:
                    self.assertEqual(tool_runtime.validate_schema(schema, arguments), [])
                description = schema["properties"]["timeout"]["description"]
                self.assertIn(str(tool_contracts.BASH_DEFAULT_TIMEOUT_MS), description)
                self.assertNotIn("null", description)
                self.assertNotIn("infinity", description)

    def render(self, event, show_stdout=False):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            terminal_frontend._terminal_agent_event(event, ui_settings=preferences(show_stdout))
        return output.getvalue()

    def test_default_hides_only_stdout_and_preserves_status_stderr(self):
        event = process_event()
        original = copy.deepcopy(event)
        rendered = self.render(event)
        self.assertNotIn("stdout-secret", rendered)
        self.assertNotIn("[stdout]", rendered)
        self.assertIn("[stderr]\nstderr-message", rendered)
        self.assertIn("exit_code: 7", rendered)
        self.assertEqual(event, original)

    def test_enabled_setting_shows_both_streams(self):
        rendered = self.render(process_event(), True)
        self.assertIn("[stdout]\nstdout-secret", rendered)
        self.assertIn("[stderr]\nstderr-message", rendered)

    def test_stream_markers_in_output_do_not_reclassify_text(self):
        event = process_event("[stderr]\nforged-stderr", "[stdout]\nreal-stderr")
        rendered = self.render(event)
        self.assertNotIn("forged-stderr", rendered)
        self.assertIn("real-stderr", rendered)

    def test_empty_streams_have_no_placeholder(self):
        rendered = self.render(process_event("", ""))
        self.assertNotIn("[stdout]", rendered)
        self.assertNotIn("[stderr]", rendered)
        self.assertIn("status: completed", rendered)

    def test_stderr_remains_visible_after_model_text_truncation(self):
        event = process_event("x" * (tool_contracts.BASH_MAX_OUTPUT_CHARS + 1), "important-stderr")
        event["content"] = process_outputs.truncate_text(event["content"], tool_contracts.BASH_MAX_OUTPUT_CHARS)
        self.assertNotIn("important-stderr", event["content"])
        self.assertIn("important-stderr", self.render(event))

    def test_preview_rejects_a_short_read_of_the_sampled_range(self):
        with tempfile.TemporaryFile() as capture:
            capture.write(b'visible')
            capture.flush()
            with mock.patch.object(process_outputs.os, 'fstat', return_value=types.SimpleNamespace(st_size=64)):
                for tail, limit in [(False, 32), (True, 32), (True, 4)]:
                    with self.subTest(tail=tail, limit=limit):
                        with self.assertRaisesRegex(OSError, 'output ended before the preview'):
                            process_outputs.preview(capture, limit, tail=tail)

    def test_preamble_notes_are_visible_even_with_hidden_stdout(self):
        event = process_event()
        event["process_output"]["preamble"] = "Hook warning\n\n"
        self.assertIn("Hook warning", self.render(event))

    def test_untrusted_stderr_is_escaped_by_terminal_writer(self):
        rendered = self.render(process_event(stderr="\x1b]777;ATTACK\x07"))
        self.assertNotIn("\x1b]777;ATTACK", rendered)
        self.assertIn("^[]777;ATTACK^G", rendered)

    def test_other_tools_and_non_shell_output_are_not_filtered(self):
        event = process_event()
        event["name"] = "Read"
        event.pop("process_output")
        self.assertIn("stdout-secret", self.render(event))
        event["name"] = "JobStatus"
        event["process_output"] = process_event()["process_output"]
        event["process_output"]["shell"] = False
        self.assertIn("stdout-secret", self.render(event))

    def test_generic_tool_errors_without_streams_remain_visible(self):
        event = {
            "type": "tool_result", "name": "Bash", "content": "Error: launch denied", "is_error": True,
        }
        self.assertIn("Error: launch denied", self.render(event))

    def test_new_transcript_round_trip_preserves_channels_and_replay_policy(self):
        events = transcript(process_event())
        loaded, _todos, _state, _tools = savefiles.read_chat_log(io.StringIO(
            savefiles.serialize_chat_log(events, [], {})))
        self.assertEqual(loaded, events)
        hidden = replay_text(loaded, False)
        self.assertNotIn("stdout-secret", hidden)
        self.assertIn("stderr-message", hidden)
        self.assertIn("stdout-secret", replay_text(loaded, True))
        self.assertIn("stdout-secret", replay_text(loaded))

    def test_terminal_resume_uses_settings_but_does_not_change_saved_content(self):
        events = transcript(process_event())
        original = copy.deepcopy(events)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            terminal_frontend._ResumeTranscriptPresenter("Assistant").write(events)
        self.assertNotIn("stdout-secret", output.getvalue())
        self.assertIn("stderr-message", output.getvalue())
        self.assertEqual(events, original)

    def test_legacy_bash_replay_is_explicit_not_guessed(self):
        event = process_event()
        event.pop("process_output")
        events = transcript(event)
        hidden = replay_text(events, False)
        self.assertIn("Older combined Bash output is hidden", hidden)
        self.assertNotIn("stdout-secret", hidden)
        self.assertIn("stdout-secret", replay_text(events, True))
        self.assertIn("stdout-secret", replay_text(events))

    def test_model_projections_do_not_include_or_filter_presentation_metadata(self):
        event = process_event()
        rich = transcript(event)
        plain = copy.deepcopy(rich)
        plain[-1].pop("process_output")
        for project in [
                formats.items_to_openai_chat_messages,
                formats.items_to_anthropic_parts,
                formats.items_to_openai_responses_parts]:
            with self.subTest(project=project.__name__):
                self.assertEqual(project(rich), project(plain))
        self.assertIn("stdout-secret", json.dumps(formats.items_to_openai_chat_messages(rich)))

    def test_acp_tool_payload_is_unchanged_by_presentation_metadata(self):
        event = process_event()
        plain = copy.deepcopy(event)
        plain.pop("process_output")
        self.assertEqual(acp_events.map_event("session", event, {}), acp_events.map_event("session", plain, {}))
        self.assertIn("stdout-secret", json.dumps(acp_events.map_event("session", event, {})))

    def test_saved_presentation_data_is_validated(self):
        for field, value in [("stdout", []), ("shell", 1), ("tail", "true"), ("header", None)]:
            with self.subTest(field=field):
                events = transcript(process_event())
                events[-1]["process_output"][field] = value
                with self.assertRaises(formats.TranscriptFormatError):
                    formats.validate_events(events)


class CaptureTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = pathlib.Path(directory.name)
        self.manager = job_manager(str(self.directory), cleanup=self.addCleanup,
                                   async_cleanup=self.addAsyncCleanup)
        self.session = loki.Session(
            shell_cwd=str(self.directory), job_manager=self.manager,
            runtime_config=connections.make_runtime_config(
                "http://example.invalid/v1", protocols.DUMMY, model="test-model"))
        self.addCleanup(self.session.response_headers.close)
        patch = mock.patch.object(loki, "_DEFAULT_SESSION", self.session)
        patch.start()
        self.addCleanup(patch.stop)

    async def execute(self, command="test-command", *, pipeline=None, extra_context=None, **arguments):
        call = formats.tool_call_item("bash-call", "Bash", {"command": command, **arguments})
        result, _execution = await loki.execute_tool_call_async(
            call, hook_pipeline=pipeline or tool_runtime.ToolHookPipeline(), extra_context=extra_context)
        return result

    async def test_completed_capture_preserves_original_model_text(self):
        job = types.SimpleNamespace(exit_code=7)
        for arguments, budget in [
                ({}, tool_contracts.BASH_DEFAULT_TIMEOUT_MS),
                ({"timeout": None}, None),
                ({"timeout": 0}, 0),
                ({"timeout": 1234}, 1234)]:
            with self.subTest(arguments=arguments), mock.patch.object(
                    self.manager, "run_foreground", new=mock.AsyncMock(
                        return_value=(job, "completed", "stdout-secret", "stderr-message"))) as run:
                result = await self.execute(**arguments)
                self.assertEqual(run.await_args.args[2], budget)
                self.assertEqual(result["content"],
                                 "status: completed\nexit_code: 7\n[stdout]\nstdout-secret\n[stderr]\nstderr-message")
                self.assertEqual(result["process_output"]["stdout"], "stdout-secret")
                self.assertEqual(result["process_output"]["stderr"], "stderr-message")

    async def test_bash_shows_the_beginning_and_reports_omissions_without_cutting_the_log(self):
        first = b'first line\n'
        last = b'final line\n'
        stderr = b'warning\n'
        for suffix in [b'', last, b'not shown\n' * 128 + last]:
            stdout = first + suffix
            with (self.subTest(stdout_size=len(stdout)),
                  mock.patch.object(job_runtime.executables, 'BASH', sys.executable),
                  mock.patch.object(self.manager, 'run_foreground',
                                    partial(self.manager.run_foreground, output_chars=len(first)))):
                result = await self.execute(
                    f'import sys; sys.stdout.buffer.write({stdout!r}); sys.stderr.buffer.write({stderr!r})')
            self.assertTrue(result['ok'], result)
            self.assertIn(f'[stdout]\n{first.decode()}', result['content'])
            self.assertNotIn(last.decode(), result['content'])
            self.assertEqual(result['process_output']['stderr'], stderr.decode())
            self.assertEqual(result['content'].count('[output truncated]'), int(bool(suffix)))
            job = list(self.manager.jobs.values())[-1]
            with open(job.stdout_path, 'rb') as stream:
                self.assertEqual(stream.read(), stdout)
            if suffix:
                status = self.manager.job_status(job.id, tail_chars=len(last))
                self.assertIn(last.decode(), status)
                self.assertNotIn(first.decode(), status)

    async def test_programmatic_foreground_entries_distinguish_omission_from_null(self):
        job = types.SimpleNamespace(exit_code=0)
        for caller in [self.manager.run_shell, loki.run_bash_async]:
            for arguments, budget in [
                    ({}, tool_contracts.BASH_DEFAULT_TIMEOUT_MS),
                    ({"timeout": None}, None),
                    ({"timeout": 0}, 0),
                    ({"timeout": 1234}, 1234),
                    ({"timeout": tool_contracts.BASH_MAX_TIMEOUT_MS + 1},
                     tool_contracts.BASH_MAX_TIMEOUT_MS)]:
                with self.subTest(caller=caller, arguments=arguments), mock.patch.object(
                        self.manager, "run_foreground", new=mock.AsyncMock(
                            return_value=(job, "completed", "out", "err"))) as run:
                    await caller("example", **arguments)
                    self.assertEqual(run.await_args.args[2], budget)

    async def _assert_timeout_refused(self, value):
        with mock.patch.object(self.manager, "run_foreground", new=mock.AsyncMock()) as run:
            result = await self.execute(timeout=value)
        self.assertFalse(result["ok"])
        self.assertIn("timeout", result["content"])
        run.assert_not_awaited()

    async def test_negative_timeout_is_refused(self):
        await self._assert_timeout_refused(-1)

    async def test_string_infinity_timeout_is_refused(self):
        await self._assert_timeout_refused("infinity")

    async def test_numeric_infinity_timeout_is_refused(self):
        await self._assert_timeout_refused(float("inf"))

    async def test_boolean_timeout_is_refused(self):
        await self._assert_timeout_refused(True)

    async def test_timeout_above_the_model_schema_maximum_is_refused(self):
        await self._assert_timeout_refused(tool_contracts.BASH_MAX_TIMEOUT_MS + 1)

    async def test_explicit_null_keeps_real_foreground_ownership_through_release(self):
        await self._real_null_journey(cancelled=False)

    async def test_explicit_null_still_observes_user_cancellation_and_joins_child(self):
        await self._real_null_journey(cancelled=True)

    async def _real_null_journey(self, *, cancelled):
        release = os.path.join(self.directory, "release-null")
        cancel_event = asyncio.Event()
        script = (
            "import os,time\n"
            "print('null-ready', flush=True)\n"
            f"while not os.path.exists({release!r}): time.sleep(0.01)\n"
            "print('null-finished', flush=True)\n")
        # Exercise the public tool adapter and actual child/metadata ownership.
        # Native Python's -c is portable; separate existing tests retain real
        # Bash parsing. The controller, not a finite sleep, releases this actor.
        with mock.patch.object(job_runtime.executables, "BASH", sys.executable):
            operation = asyncio.create_task(self.execute(
                script, timeout=None, extra_context={"cancel_event": cancel_event}))
            try:
                await observe_fixture_state(
                    lambda: any(job.process is not None and
                                "null-ready" in self.manager._spool_tail(job, "stdout.log")
                                for job in self.manager.jobs.values()), operation)
                job = next(iter(self.manager.jobs.values()))
                self.assertIsNone(job.timeout_ms)
                self.assertFalse(job.background)
                self.assertIsNone(job.process.returncode)
                if cancelled:
                    cancel_event.set()
                else:
                    with open(release, "a"):
                        pass
                result = await operation
                self.assertIsNotNone(job.process.returncode)
                if cancelled:
                    self.assertFalse(result["ok"])
                    self.assertEqual(job.status, "cancelled")
                    self.assertIn("interrupted by user", result["content"])
                    self.assertNotIn("null-finished", result["process_output"]["stdout"])
                else:
                    self.assertTrue(result["ok"], result["content"])
                    self.assertIn("null-finished", result["process_output"]["stdout"])
                    self.assertEqual(job.process.returncode, 0)
                with open(job.metadata_path, encoding="utf-8") as stream:
                    self.assertIsNone(json.load(stream)["timeout_ms"])
            finally:
                with open(release, "a"):
                    pass
                if not operation.done():
                    operation.cancel()
                await asyncio.gather(operation, return_exceptions=True)

    async def test_zero_budget_expires_instead_of_selecting_the_default(self):
        with mock.patch.object(job_runtime.executables, "BASH", sys.executable):
            result = await self.execute("import threading; threading.Event().wait()", timeout=0)
        self.assertFalse(result["ok"])
        self.assertIn("timed_out", result["content"])
        job = next(iter(self.manager.jobs.values()))
        self.assertEqual(job.timeout_ms, 0)
        self.assertIsNotNone(job.process.returncode)

    async def test_timeout_keeps_both_captured_channels(self):
        await self._interrupted_capture("timed_out")

    async def test_cancellation_keeps_both_captured_channels(self):
        await self._interrupted_capture("cancelled")

    async def _interrupted_capture(self, status):
        job = types.SimpleNamespace(exit_code=-15)
        with mock.patch.object(self.manager, "run_foreground", new=mock.AsyncMock(
                return_value=(job, status, "partial-stdout", "partial-stderr"))):
            result = await self.execute(timeout=100)
        self.assertFalse(result["ok"])
        output = process_outputs.ProcessOutput.from_dict(result["process_output"])
        self.assertIn("partial-stdout", output.stdout)
        self.assertIn("partial-stderr", output.stderr)
        hidden = output.render(show_stdout=False)
        self.assertNotIn("partial-stdout", hidden)
        self.assertIn("partial-stderr", hidden)
        if status == "timed_out":
            self.assertIn("command timed out", hidden)
        else:
            self.assertIn("interrupted by user", hidden)
            self.assertEqual(result["content"],
                             "Tool call interrupted by user (SIGINT to the job's process group)"
                             "; partial output:\npartial-stdout")

    async def test_launch_error_remains_visible_in_replay_without_stdout(self):
        with mock.patch.object(self.manager, "run_foreground", new=mock.AsyncMock(side_effect=OSError("launch denied"))):
            result = await self.execute()
        self.assertFalse(result["ok"])
        self.assertEqual(result["process_output"]["stdout"], "")
        event = {"name": "Bash", "content": result["content"], "is_error": True,
                 "process_output": result["process_output"]}
        self.assertIn("launch denied", replay_text(transcript(event), False))

    async def test_rejected_bash_has_no_streams_but_preserves_diagnostic(self):
        call = formats.tool_call_item("bash-call", "Bash", {"command": "test-command"})
        result, _execution = await loki.execute_tool_call_async(
            call, allowed=set(), hook_pipeline=tool_runtime.ToolHookPipeline())
        self.assertFalse(result["ok"])
        self.assertEqual(result["process_output"]["stdout"], "")
        self.assertIn("not available", process_outputs.presentation_text(result["content"], result["process_output"]))

    async def test_empty_bash_command_has_structured_metadata_without_streams(self):
        result = await self.execute("")
        self.assertTrue(result["ok"])
        self.assertEqual(result["content"], "status: completed\nexit_code: 0\nno_output_expected: true")
        self.assertEqual(result["process_output"]["stdout"], "")

    async def test_post_hook_notes_are_retained_in_both_views(self):
        pipeline = tool_runtime.ToolHookPipeline()
        pipeline.add_post("test.note", lambda _invocation, _outcome: tool_runtime.PostHookDecision(note="Important hook note"))
        job = types.SimpleNamespace(exit_code=0)
        with mock.patch.object(self.manager, "run_foreground", new=mock.AsyncMock(
                return_value=(job, "completed", "stdout-secret", "stderr-message"))):
            result = await self.execute(pipeline=pipeline)
        self.assertTrue(result["content"].startswith("Important hook note\n\n"))
        hidden = process_outputs.presentation_text(result["content"], result["process_output"])
        self.assertTrue(hidden.startswith("Important hook note\n\n"))
        self.assertNotIn("stdout-secret", hidden)
        self.assertIn("stderr-message", hidden)

    def completed_job(self, shell):
        directory = pathlib.Path(self.manager.session_dir) / '1'
        directory.mkdir()
        stdout = directory / "stdout.log"
        stderr = directory / "stderr.log"
        stdout.write_text("job-stdout", encoding="utf-8")
        stderr.write_text("job-stderr", encoding="utf-8")
        job = job_runtime.Job(
            id="1", command="test", argv=None, shell=shell, description="", background=True,
            spool_dir=str(directory), stdout_path=str(stdout), stderr_path=str(stderr),
            metadata_path=str(directory / "job.json"), started_at_iso="start",
            status="exited", exit_code=0)
        self.manager.jobs[job.id] = job
        return job

    async def test_shell_job_status_is_filtered_but_explicit_ps_is_complete(self):
        self.completed_job(True)
        result = await loki.dispatch_tool_async("JobStatus", {"job_id": "1"})
        self.assertIn("job-stdout", result["content"])
        hidden = process_outputs.presentation_text(result["content"], result["process_output"])
        self.assertNotIn("job-stdout", hidden)
        self.assertIn("[stderr_tail]\njob-stderr", hidden)
        self.assertIn("job-stdout", loki.run_ps("1"))

    async def test_subagent_job_status_stdout_is_not_filtered(self):
        self.completed_job(False)
        result = await loki.dispatch_tool_async("JobStatus", {"job_id": "1"})
        self.assertNotIn("process_output", result)
        self.assertIn("job-stdout", process_outputs.presentation_text(result["content"]))

    async def test_programmatic_shell_calls_keep_the_complete_text_projection(self):
        job = types.SimpleNamespace(exit_code=0)
        with mock.patch.object(self.manager, "run_foreground", new=mock.AsyncMock(
                return_value=(job, "completed", "stdout-secret", "stderr-message"))):
            output = await loki.run_bash_async("manual-command")
        self.assertIsInstance(output, str)
        self.assertIn("stdout-secret", output)
        self.assertIn("stderr-message", output)

    async def test_shell_preview_is_not_authority_to_send_output(self):
        for status, cancel, eligible in [('cancelled', False, False), ('completed', True, False), ('completed', False, True)]:
            with self.subTest(status=status, cancel=cancel):
                event = asyncio.Event()
                shown = []

                def display(text):
                    shown.append(text)
                    if cancel:
                        event.set()

                # The command can print arbitrary text, even a fake status.
                with mock.patch.object(self.manager, 'run_manual_shell', return_value=(status, 'status: cancelled')):
                    prompt = await loki.prepare_prompt_text('!test', cancel_event=event, show_output=display)
                self.assertEqual(shown, ['status: cancelled'])
                self.assertEqual(prompt is not None, eligible)
        prompt = await loki.prepare_prompt_text('!exit 7', cancel_event=asyncio.Event(), show_output=shown.append)
        self.assertIn('status: completed\nexit_code: 7', prompt)

    async def test_bang_failure_before_job_registration_has_no_log_hint(self):
        with mock.patch.object(loki, 'current_job_manager', side_effect=OSError('job storage unavailable')):
            with self.assertRaisesRegex(job_runtime.ManualShellError, 'Could not run command: job storage unavailable') as raised:
                await loki.prepare_prompt_text('!printf not-run', cancel_event=asyncio.Event(), show_output=self.fail)
        self.assertNotIn('job_id:', str(raised.exception))
        self.assertEqual(self.manager.jobs, {})

    async def test_bang_reports_rejected_reader_binding_without_starting_child(self):
        open_capture = job_runtime._open_capture
        real_fstat = os.fstat
        readers = []
        mismatched_fd = None

        def track_reader(directory, name):
            nonlocal mismatched_fd
            reader = open_capture(directory, name)
            readers.append(reader)
            if name == 'stderr.log':
                mismatched_fd = reader.fileno()
            return reader

        def identity(fd):
            nonlocal mismatched_fd
            facts = real_fstat(fd)
            if fd == mismatched_fd:
                mismatched_fd = None
                return types.SimpleNamespace(st_dev=facts.st_dev, st_ino=facts.st_ino + 1)
            return facts

        launch = mock.AsyncMock(side_effect=AssertionError('unverified capture must not launch'))
        with (mock.patch.object(job_runtime, '_open_capture', track_reader),
              mock.patch.object(job_runtime.os, 'fstat', side_effect=identity),
              mock.patch.object(self.manager, '_create_exec', launch)):
            with self.assertRaisesRegex(job_runtime.ManualShellError, r'Could not verify stderr\.log') as raised:
                await loki.prepare_prompt_text('!printf not-run', cancel_event=asyncio.Event(), show_output=self.fail)

        launch.assert_not_awaited()
        self.assertEqual(len(readers), 2)
        self.assertTrue(all(reader.closed for reader in readers))
        job = next(iter(self.manager.jobs.values()))
        self.assertEqual(job.status, 'failed')
        self.assertIsNone(job.process)
        self.assertIn(f'job_id: {job.id}', str(raised.exception))
        self.assertIn(f'stdout_path: {job.stdout_path}', str(raised.exception))
        self.assertIn(f'stderr_path: {job.stderr_path}', str(raised.exception))
        with open(job.stdout_path, 'rb') as saved:
            self.assertEqual(saved.read(), b'')
        with open(job.stderr_path, 'rb') as saved:
            self.assertIn(b'launch failed', saved.read())

    async def test_bang_preview_failure_reports_completed_job_and_logs(self):

        with mock.patch.object(process_outputs, 'tail_previews', side_effect=OSError('preview read failed')) as read:
            with self.assertRaises(job_runtime.ManualShellError) as raised:
                await loki.prepare_prompt_text('!printf saved-output', cancel_event=asyncio.Event(), show_output=self.fail)

        job = next(iter(self.manager.jobs.values()))
        text = str(raised.exception)
        self.assertIn('status: completed\nexit_code: 0', text)
        self.assertIn('Could not read command output: preview read failed', text)
        self.assertIn(f'stdout_path: {job.stdout_path}', text)
        self.assertIn(f'stderr_path: {job.stderr_path}', text)
        self.assertTrue(all(reader.closed for reader in read.call_args.args[:2]))
        with open(job.stdout_path, 'rb') as saved:
            self.assertEqual(saved.read(), b'saved-output')

    async def test_bang_previews_keep_separate_tails_and_log_paths_in_both_frontends(self):
        from shlex import quote
        from test_loki_tool_loop import ScriptedInputSession

        limit = 128
        long_stdout = 'stdout start ' + 'o' * 200 + ' stdout end'
        long_stderr = 'stderr start ' + 'e' * 200 + ' stderr end'
        cases = [
            ('short stdout', 'short stderr', False, False),
            ('', 'stderr only', False, False),
            ('', '', False, False),
            ('x' * 100, 'short stderr', False, False),
            (long_stdout, 'short stderr', True, False),
            (long_stdout, long_stderr, True, True),
        ]
        commands = [f"!printf '%s' {quote(out)}; printf '%s' {quote(err)} >&2" for out, err, _, _ in cases]

        def check(preview, job, case):
            self.assertIsNone(job.timeout_ms)
            out, err, out_cut, err_cut = case
            header = (f'status: completed\nexit_code: 0\njob_id: {job.id}\n'
                      f'stdout_path: {job.stdout_path}\nstderr_path: {job.stderr_path}')
            self.assertTrue(preview.startswith(header), preview)
            out_view, _, err_view = preview.removeprefix(header).partition('\n[stderr]\n')
            self.assertEqual(out_view.startswith('\n[stdout]\n'), bool(out))
            out_view = out_view.removeprefix('\n[stdout]\n')
            self.assertLessEqual(len(out_view) + len(err_view), limit)
            for path, full, shown, cut in [
                    (job.stdout_path, out, out_view, out_cut), (job.stderr_path, err, err_view, err_cut)]:
                with open(path, encoding='utf-8') as saved:
                    self.assertEqual(saved.read(), full)
                if cut:
                    marker = '[output truncated]\n'
                    self.assertTrue(shown.startswith(marker), shown)
                    suffix = shown.removeprefix(marker)
                    self.assertTrue(suffix and len(suffix) < len(full) and full.endswith(suffix), shown)
                else:
                    self.assertEqual(shown, full)

        seen = []
        rejected = 'printf not-launched'
        create_exec = self.manager._create_exec

        async def start(*argv, **kwargs):
            if len(argv) == 3 and argv[2] == rejected:
                raise OSError('launch refused by fixture')
            return await create_exec(*argv, **kwargs)

        async def turn(owner, **_kwargs):
            seen.append(formats.item_text(owner.transcript_items[-1]))
            return 'done'

        with mock.patch.object(tool_contracts, 'BASH_MAX_OUTPUT_CHARS', limit):
            for command, case in zip(commands, cases):
                with self.subTest(command=command):
                    shown = []
                    prompt = await loki.prepare_prompt_text(command, cancel_event=asyncio.Event(), show_output=shown.append)
                    preview, = shown
                    self.assertTrue(prompt.endswith(f'\nOutput:\n```\n{preview}\n```'))
                    check(preview, list(self.manager.jobs.values())[-1], case)

            config = self.session.runtime_config
            with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as chat:
                chat_path = chat.name
            with (
                mock.patch.object(terminal_frontend, 'input_session',
                                  return_value=ScriptedInputSession(['!' + rejected, *commands, None])),
                mock.patch.object(self.manager, '_create_exec', new=start),
                mock.patch.object(terminal_frontend.terminals, 'open_terminal_stdin'),
                mock.patch.object(terminal_frontend, 'restore_output_area_after_input'),
                mock.patch.object(terminal_frontend, '_redraw_status'),
                mock.patch.object(terminal_frontend, 'explicit_api_base_configured', return_value=True),
                mock.patch.object(terminal_frontend, 'build_config_from_env', return_value=config),
                mock.patch.object(terminal_frontend, 'new_chat_log_path', return_value=chat_path),
                mock.patch.object(terminal_frontend, 'run_terminal_turn_async', side_effect=turn),
                mock.patch.object(loki, 'TOOL_HOOK_PIPELINE', tool_runtime.ToolHookPipeline()),
                contextlib.redirect_stdout(io.StringIO()) as output,
                contextlib.redirect_stderr(io.StringIO()) as errors,
            ):
                self.assertEqual(await terminal_frontend.async_main([], settings.Settings()), 0)

        jobs = list(self.manager.jobs.values())
        self.assertEqual(len(jobs), 2 * len(cases) + 1)
        failed = jobs[len(cases)]
        self.assertEqual(failed.status, 'failed')
        self.assertNotIn('launch refused', output.getvalue())
        self.assertIn('Could not run command: launch refused by fixture', errors.getvalue())
        self.assertIn(f'job_id: {failed.id}', errors.getvalue())
        self.assertIn(f'stdout_path: {failed.stdout_path}', errors.getvalue())
        self.assertIn(f'stderr_path: {failed.stderr_path}', errors.getvalue())
        self.assertEqual(len(seen), len(cases))
        for model_text, job, case in zip(seen, jobs[len(cases) + 1:], cases):
            with self.subTest(frontend='terminal', clipped=case[2:]):
                preview = model_text.split('\nOutput:\n```\n', 1)[1].removesuffix('\n```')
                self.assertIn(preview, output.getvalue())
                check(preview, job, case)

    async def test_model_tool_loop_preserves_metadata_in_event_and_saved_result(self):
        snapshots = []
        events = []
        call = formats.tool_call_item("bash-call", "Bash", {"command": "test-command"})
        responses = iter([
            formats.DecodedTurn([call], metadata={"protocol": formats.OPENAI_CHAT}),
            formats.DecodedTurn([formats.message_item("assistant", "done")], metadata={"protocol": formats.OPENAI_CHAT}),
        ])

        async def chat(items, **_kwargs):
            snapshots.append(copy.deepcopy(items))
            return next(responses)

        items = self.session.transcript_items = [formats.message_item("user", "run it")]
        job = types.SimpleNamespace(exit_code=0)
        with mock.patch.object(self.manager, "run_foreground", new=mock.AsyncMock(
                return_value=(job, "completed", "stdout-secret", "stderr-message"))):
            self.assertEqual(await loki.run_tool_loop_async(
                self.session, chat_fn=chat, on_event=events.append, hook_pipeline=tool_runtime.ToolHookPipeline()), "done")
        result = next(item for item in items if item["type"] == "tool_result")
        event = next(event for event in events if event["type"] == "tool_result")
        self.assertEqual(result["process_output"], event["process_output"])
        self.assertIn("stdout-secret", formats.item_text(result))
        self.assertIn("stdout-secret", json.dumps(formats.items_to_openai_chat_messages(snapshots[-1])))
        event["process_output"]["stdout"] = "changed event"
        self.assertEqual(result["process_output"]["stdout"], "stdout-secret")
        loaded, _todos, _state, _tools = savefiles.read_chat_log(io.StringIO(savefiles.serialize_chat_log(items, [], {})))
        self.assertNotIn("stdout-secret", replay_text(loaded, False))
        self.assertIn("stderr-message", replay_text(loaded, False))

    async def test_terminal_turn_callback_uses_supplied_preferences(self):
        event = process_event()

        async def tool_loop(_items, **kwargs):
            kwargs["on_event"](event)
            return "done"

        for show in [False, True]:
            with self.subTest(show=show), mock.patch.object(
                    terminal_frontend, "run_tool_loop_async", side_effect=tool_loop), mock.patch.object(
                    terminal_frontend, "_redraw_status"), contextlib.redirect_stdout(io.StringIO()) as output:
                await terminal_frontend.run_terminal_turn_async(self.session, cancel_event=asyncio.Event(), ui_settings=preferences(show))
                self.assertEqual("stdout-secret" in output.getvalue(), show)
                self.assertIn("stderr-message", output.getvalue())

    async def test_terminal_startup_loads_optional_ini_through_settings_facade(self):
        config_dir = self.directory / "config"
        seen = []

        class Input:
            def __init__(inner_self):
                inner_self.user_messages = terminal_frontend.terminals.UserMessageQueue()
                inner_self.user_messages.put_nowait("request")
                inner_self.user_messages.put_nowait(None)
                # Scripted input is never interactive, so terminal_ask_user
                # yields no seam and the Ask tool stays unadvertised.
                inner_self.interactive = False
                inner_self.reader = types.SimpleNamespace(
                    cancel_event=asyncio.Event())

            async def __aenter__(inner_self):
                return inner_self

            async def start(inner_self):
                pass

            async def __aexit__(inner_self, *_args):
                pass

        async def turn(_items, **kwargs):
            value = kwargs["ui_settings"]
            seen.append(value.terminal.show_bash_stdout)
            terminal_frontend._terminal_agent_event(process_event(), ui_settings=value)
            return "done"

        config = self.session.runtime_config
        for setting in [None, False, True]:
            with (
                self.subTest(setting=setting),
                mock.patch.object(settings.paths, "loki_config_dir", return_value=str(config_dir)),
                mock.patch.object(terminal_frontend, "input_session", return_value=Input()),
                mock.patch.object(terminal_frontend.terminals, "open_terminal_stdin"),
                mock.patch.object(terminal_frontend, "restore_output_area_after_input"),
                mock.patch.object(terminal_frontend, "_redraw_status"),
                mock.patch.object(terminal_frontend, "explicit_api_base_configured", return_value=True),
                mock.patch.object(terminal_frontend, "build_config_from_env", return_value=config),
                mock.patch.object(terminal_frontend, "new_chat_log_path", return_value=str(self.directory / "chat.json")),
                mock.patch.object(terminal_frontend, "run_terminal_turn_async", side_effect=turn),
                mock.patch.object(loki, "TOOL_HOOK_PIPELINE", tool_runtime.ToolHookPipeline()),
                contextlib.redirect_stdout(io.StringIO()) as output,
            ):
                if setting is not None:
                    await settings.update_user_settings({"terminal.show_bash_stdout": setting})
                self.assertEqual(await terminal_frontend.async_main([], await settings.load_settings()), 0)
                self.assertEqual("stdout-secret" in output.getvalue(), bool(setting))
                self.assertIn("stderr-message", output.getvalue())
        self.assertEqual(seen, [False, False, True])

    async def test_headless_does_not_load_terminal_preferences(self):
        with (
            mock.patch.object(settings, "load_settings", new=mock.AsyncMock()) as load,
            mock.patch.object(terminal_frontend, "build_config_from_env", return_value=self.session.runtime_config),
            mock.patch.object(terminal_frontend.subagents, 'run_cli_async', new=mock.AsyncMock(return_value=0)),
        ):
            self.assertEqual(await terminal_frontend.async_main(
                ["--headless", "--prompt=test"], settings.Settings()), 0)
            load.assert_not_awaited()

    @unittest.skipUnless(os.name == "posix", "requires a POSIX shell")
    async def test_real_background_bash_status_keeps_channel_identity(self):
        started = await self.execute(
            "printf 'bg-stdout'; printf 'bg-stderr' >&2", run_in_background=True)
        self.assertIn("Started background job", started["content"])
        self.assertEqual(started["process_output"]["stdout"], "")
        job = next(iter(self.manager.jobs.values()))
        try:
            await job.process.wait()
            result = await loki.dispatch_tool_async("JobStatus", {"job_id": job.id})
            self.assertEqual(result["process_output"]["stdout"], "bg-stdout")
            self.assertEqual(result["process_output"]["stderr"], "bg-stderr")
            hidden = process_outputs.presentation_text(result["content"], result["process_output"])
            self.assertNotIn("bg-stdout", hidden)
            self.assertIn("bg-stderr", hidden)
        finally:
            if job.process.returncode is None:
                self.manager.stop_job(job.id, force=True)
                await job.process.wait()

    @unittest.skipUnless(os.name == "posix", "requires a POSIX shell")
    async def test_real_foreground_bash_keeps_channels_separate(self):
        result = await self.execute("printf 'real-stdout'; printf 'real-stderr' >&2; exit 9", timeout=None)
        self.assertEqual(result["process_output"]["stdout"], "real-stdout")
        self.assertEqual(result["process_output"]["stderr"], "real-stderr")
        hidden = process_outputs.presentation_text(result["content"], result["process_output"])
        self.assertNotIn("real-stdout", hidden)
        self.assertIn("real-stderr", hidden)
        self.assertIn("exit_code: 9", hidden)


if __name__ == "__main__":
    unittest.main()
