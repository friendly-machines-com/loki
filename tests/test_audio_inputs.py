"""Local audio must reach only a compatible connection, not a display frame."""

import base64
import copy
import hashlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from audio_fixtures import wav_bytes
from config_fixtures import setUpModule as set_up_config
from image_fixtures import PNG_BYTES
from response_header_fixtures import setUpModule as set_up_response_headers
from loki_agent import acp_events, acp_worker, attachments, audio_formats, connections, formats, loki
from loki_agent import model_requests, models, openai_models, protocols, replays, savefiles, tool_runtime
from loki_agent.credentials import CredentialStore


def setUpModule():
    set_up_config()
    set_up_response_headers()


def box(tag, payload):
    return (len(payload) + 8).to_bytes(4) + tag + payload


def m4a(*handlers):
    tracks = b''.join(box(b'trak', box(b'mdia', box(b'hdlr', bytes(8) + name))) for name in handlers)
    return box(b'ftyp', b'M4A ' + bytes(8)) + box(b'moov', tracks) + box(b'mdat', b'frames')


def element(tag, payload):
    return tag + bytes([128 + len(payload)]) + payload


def webm(*types):
    tracks = b''.join(element(b'\xae', element(b'\x83', bytes([kind]))) for kind in types)
    header = element(b'\x1aE\xdf\xa3', element(b'B\x82', b'webm'))
    return header + b'\x18S\x80g\xff' + element(b'\x16T\xaek', tracks) + element(b'\x1fC\xb6u', b'frames')


def ogg(serial, codec):
    return b'OggS\x00\x02' + bytes(8) + serial.to_bytes(4, 'little') + bytes(8) + bytes([1, len(codec)]) + codec


class RecordingTests(unittest.TestCase):
    def test_audio_signatures_and_transport_formats(self):
        samples = {
            'wav': wav_bytes(), 'mp3': b'ID3\x04' + bytes(6) + b'\xff\xfb\x90\x00' + bytes(413),
            'm4a': m4a(b'soun'), 'ogg': ogg(1, b'OpusHead'), 'webm': webm(2),
        }
        for fmt, data in samples.items():
            with self.subTest(fmt=fmt):
                self.assertEqual(audio_formats.identify(data), fmt)
                block = attachments.audio_attachment_from_bytes('unknown', data, samples).content_block()
                events = [formats.message_item('user', [block])]
                _, items = formats.items_to_openai_responses_parts(events)
                wire = items[0]['content'][0]
                self.assertEqual(wire['type'], 'input_audio')
                self.assertEqual(wire['audio_url'], 'data:' + audio_formats.MEDIA_TYPES[fmt] + ';base64,'
                                 + base64.b64encode(data).decode())
                self.assertEqual(formats._responses_content_block(wire)['source'], block['source'])
                chat = formats.items_to_openai_chat_messages(events)[0]['content']
                if fmt in ['wav', 'mp3']:
                    self.assertEqual(chat[0]['input_audio'], {'format': fmt, 'data': block['source']['data']})
                else:
                    self.assertIn('Audio omitted', str(chat))
                    with self.assertRaises(attachments.AttachmentError):
                        attachments.audio_attachment_from_bytes('sample', data, ['wav', 'mp3'])

    @unittest.skipUnless(os.open in os.supports_dir_fd, 'relative attachment lookup needs dir_fd')
    def test_relative_audio_uses_shell_directory_and_rechecks_connection(self):
        data = wav_bytes()
        name = ' literal clip.wav '
        with tempfile.TemporaryDirectory() as directory:
            parent = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                fd = os.open(name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=parent)
                with os.fdopen(fd, 'wb') as stream:
                    stream.write(data)
            finally:
                os.close(parent)
            item = attachments.load_attachment(name, 'audio', base_dir=directory, allowed_audio={'wav'})
        self.assertEqual(item.path, name)
        with self.assertRaises(attachments.AttachmentError):
            item.content_block(allowed_audio=frozenset())
        block = item.content_block(allowed_audio={'wav'})
        self.assertEqual(base64.b64decode(block['source']['data']), data)

    def test_malformed_saved_audio_is_not_forwarded(self):
        block = {'type': 'audio', 'source': {'type': 'base64', 'format': 'wav', 'data': ['invalid']}}
        events = [formats.message_item('user', [block])]
        for encode in [formats.items_to_openai_responses_parts, formats.items_to_openai_chat_messages]:
            with self.assertRaises(formats.ProjectionError):
                encode(events)
            self.assertIn('Audio omitted', str(encode(events, allowed_audio=frozenset())))

    def test_video_ambiguous_and_truncated_containers_are_not_audio(self):
        for data in [b'', b'not audio', b'ID3\x04' + bytes(6), b'\xff\xfb\x90\x00', wav_bytes()[:-1],
                     m4a(b'soun', b'vide'), m4a(b'soun')[:-1], m4a(), webm(1, 2), webm(2)[:-1], webm(),
                     ogg(1, b'OpusHead') + ogg(2, b'\x80theora'), ogg(1, b'OpusHead')[:-1]]:
            with self.subTest(data=data[:16]), self.assertRaises(ValueError):
                audio_formats.identify(data)

    def test_audio_errors_forbid_replay_of_rejected_request(self):
        error = {'code': 'audio_too_large', 'message': 'The audio input is too long.'}
        http = model_requests.ApiError('https://example.test', 400, 'Bad Request', json.dumps({'error': error}))
        stream = protocols.response_failed_error({'response': {'error': error}})
        self.assertFalse(stream.retryable)
        for failure in [stream, http]:
            self.assertTrue(model_requests.failure_event(failure)['retry_forbidden'])

    def test_catalog_named_and_saved_connections_do_not_confuse_providers(self):
        leaf = {'id': 'voice', 'modalities': {'input': ['text', 'image', 'audio', 'pdf', 'video']}}
        credentials = CredentialStore({'TEST_KEY': 'secret'})
        config = connections.config_from_modelsdev_selection(
            'test', {'api': 'https://example.test/v1/chat/completions', 'env': ['TEST_KEY']}, leaf, credentials)
        descriptor = connections.connection_descriptor_from_config(config)
        saved = descriptor.to_dict()
        self.assertEqual(set(saved['input_modalities']), set(leaf['modalities']['input']))
        restored = connections.ConnectionDescriptor.from_dict(saved)
        self.assertEqual(connections.config_from_named_connection(restored).chat_provider.audio_formats, {'wav', 'mp3'})
        for key, value in [('LOKI_MODEL', 'other'), ('LOKI_PROVIDER', protocols.OPENAI_RESPONSES)]:
            changed = CredentialStore({'TEST_KEY': 'secret', key: value})
            self.assertFalse(connections.config_from_connection_descriptor(restored, changed).chat_provider.audio_formats)
        for invalid in ['audio', ['audio', 4], ['audio', '\x1b']]:
            with self.assertRaises(connections.ConnectionDescriptorError):
                connections.ConnectionDescriptor.from_dict({**saved, 'input_modalities': invalid})
            self.assertFalse(models.input_modalities({'modalities': {'input': invalid}}))
        del saved['input_modalities']
        self.assertFalse(connections.ConnectionDescriptor.from_dict(saved).input_modalities)


class AudioInputTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        self.session = loki.Session(shell_cwd=self.directory, runtime_config=self.config())
        self.addCleanup(self.session.response_headers.close)
        self.enterContext(mock.patch.object(loki, '_DEFAULT_SESSION', self.session))
        self.data = wav_bytes()
        self.encoded = base64.b64encode(self.data).decode()
        fd, self.path = tempfile.mkstemp(dir=self.directory, suffix=' misleading.jpg')
        with os.fdopen(fd, 'wb') as stream:
            stream.write(self.data)

    def config(self, protocol=protocols.OPENAI_RESPONSES, *, lite=None, audio=True):
        profile = None if lite is None else openai_models.CodexModelRequestProfile(
            use_responses_lite=lite, supports_parallel_tool_calls=True,
            supports_reasoning_summaries=False, default_reasoning_level=None,
            default_reasoning_summary=None, supports_verbosity=False, default_verbosity=None)
        return connections.make_runtime_config(
            'https://example.test/v1', protocol, model='test', input_modalities=['text', 'audio'] if audio else [],
            openai_request_profile=profile, provider_id=None if lite is None else 'openai-subscription')

    async def test_read_projects_after_all_results_and_preserves_original_snapshot(self):
        call = formats.tool_call_item('clip', 'Read', {'file_path': self.path, 'limit': 1, 'offset': 200})
        other = formats.tool_call_item('other', 'Read', {'file_path': 'another'})
        outcome, _ = await loki.execute_tool_call_async(call, hook_pipeline=tool_runtime.ToolHookPipeline())
        self.assertTrue(outcome['ok'], outcome)
        self.assertEqual(self.session.file_observations[self.path].digest, hashlib.sha256(self.data).hexdigest())
        os.unlink(self.path)
        result = formats.tool_result_for_call(call, outcome['content'], process_output=outcome['process_output'])
        for view in [str(replays.classify_event(result)), json.dumps(acp_events.map_event('id', result, {}))]:
            self.assertIn('[Audio content]', view)
            self.assertNotIn(self.encoded, view)
        history = [formats.message_item('user', 'listen'), formats.model_response_event(
            formats.OPENAI_RESPONSES, [call, other]), result, formats.tool_result_for_call(other, 'second')]
        events, *_ = savefiles.read_chat_log(io.StringIO(savefiles.serialize_chat_log(history, [], {})))
        for protocol, lite in [(protocols.OPENAI_CHAT, None), (protocols.OPENAI_RESPONSES, None),
                               (protocols.OPENAI_RESPONSES, True), (protocols.OPENAI_RESPONSES, False)]:
            with self.subTest(protocol=protocol, lite=lite):
                provider = self.config(protocol, lite=lite).chat_provider
                payload = provider.streaming_chat_payload(events, [], 'test')
                messages = payload.get('messages', payload.get('input'))
                self.assertEqual(messages[-1]['role'], 'user')
                self.assertIn('clip', messages[-1]['content'][0]['text'])
                self.assertEqual(json.dumps(payload).count(self.encoded), 1)
                if protocol == protocols.OPENAI_CHAT:
                    self.assertEqual([m['role'] for m in messages[-3:]], ['tool', 'tool', 'user'])
                    self.assertEqual(messages[-1]['content'][1]['input_audio']['data'], self.encoded)
                else:
                    self.assertEqual([m['call_id'] for m in messages[-3:-1]], ['clip', 'other'])
                    self.assertEqual(messages[-1]['content'][1]['audio_url'], 'data:audio/wav;base64,' + self.encoded)
        for protocol in [protocols.OPENAI_CHAT, protocols.OPENAI_RESPONSES, protocols.ANTHROPIC_MESSAGES]:
            provider = self.config(protocol, audio=False).chat_provider
            request = json.dumps(provider.chat_payload(events, None, 'test'))
            self.assertIn('Audio omitted', request)
            self.assertNotIn(self.encoded, request)
        self.assertEqual(events, history)

    async def test_unsupported_and_oversize_reads_leave_no_observation(self):
        with mock.patch.object(attachments, 'ATTACHMENT_MAX_BYTES', len(self.data) - 1):
            result = await loki.dispatch_tool_async('Read', {'file_path': self.path})
            self.assertFalse(result['ok'])
            self.assertIn('maximum', result['content'])
        self.session.runtime_config = self.config(audio=False)
        result = await loki.dispatch_tool_async('Read', {'file_path': self.path})
        self.assertFalse(result['ok'])
        self.assertNotIn(self.path, self.session.file_observations)
        self.assertNotIn(self.encoded, str(result))

    async def test_delegation_and_model_switch(self):
        env = loki._subagent_env(environ={})
        credentials = CredentialStore.capture(env)
        self.session.runtime_config = connections.build_config_from_env(credentials=credentials)
        loki.delegated_turn_settings(credentials)
        self.assertIn('wav', loki.current_config().chat_provider.audio_formats)
        loki.reinstall_provider(model='other')
        self.assertFalse(loki.current_config().chat_provider.audio_formats)

    async def test_rejected_recording_does_not_publish_a_mode_change_or_partial_prompt(self):
        clip = attachments.audio_attachment_from_bytes(self.path, self.data, self.session.audio_formats)
        self.session.agent_mode = 'plan'
        self.session.runtime_config = self.config(audio=False)
        with self.assertRaises(attachments.AttachmentError):
            loki.publish_user_prompt(self.session, 'rejected', [clip], prepare_save=None)
        self.assertEqual(self.session.transcript_items, [])
        self.session.runtime_config = self.config()
        loki.publish_user_prompt(self.session, 'listen', [clip], prepare_save=None)
        instruction, prompt = self.session.transcript_items
        self.assertIn('Plan mode', formats.item_text(instruction))
        self.assertEqual(prompt['content'], [formats.text_block('listen'), clip.content_block()])

    async def test_acp_stages_mixed_snapshots_without_raw_frames(self):
        updates = []
        worker = acp_worker.Worker(self.session, updates.append)
        self.addAsyncCleanup(worker.close)
        captured = []

        async def sample(events, **kwargs):
            captured.append(copy.deepcopy(events[-1]))
            return formats.DecodedTurn([formats.message_item('assistant', 'done')], {'protocol': formats.OPENAI_RESPONSES})

        async def prompt(text):
            return await worker.prompt({'sessionId': 'worker', 'prompt': [formats.text_block(text)]})

        with mock.patch.object(loki, 'async_chat_completion', sample):
            await prompt('/audio ' + self.path)
            with open(self.path, 'wb') as stream:
                stream.write(PNG_BYTES)
            await prompt('/image ' + self.path)
            self.session.runtime_config = self.config(audio=False)
            with self.assertRaisesRegex(acp_worker.TurnFailure, 'compatible model'):
                await prompt('rejected')
            self.assertFalse(captured)
            self.assertEqual(self.session.transcript_items, [])
            self.session.runtime_config = self.config()
            await prompt('compare')
            await prompt('next')
        self.assertEqual([block['type'] for block in captured[0]['content']], ['text', 'audio', 'image'])
        self.assertEqual(captured[0]['content'][1]['source']['data'], self.encoded)
        self.assertEqual(captured[1]['content'], [formats.text_block('next')])
        self.assertNotIn(self.encoded, json.dumps(updates))
