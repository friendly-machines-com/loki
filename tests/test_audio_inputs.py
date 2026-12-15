"""Local audio must reach only a compatible connection, not a display frame."""

import json
import unittest

from config_fixtures import setUpModule as set_up_config
from response_header_fixtures import setUpModule as set_up_response_headers
from loki_agent import connections, formats, model_requests, models, protocols
from loki_agent.credentials import CredentialStore


def setUpModule():
    set_up_config()
    set_up_response_headers()


class RecordingTests(unittest.TestCase):
    def test_malformed_saved_audio_is_not_forwarded(self):
        block = {'type': 'audio', 'source': {'type': 'base64', 'format': 'wav', 'data': ['invalid']}}
        events = [formats.message_item('user', [block])]
        for encode in [formats.items_to_openai_responses_parts, formats.items_to_openai_chat_messages]:
            with self.assertRaises(formats.ProjectionError):
                encode(events)
            self.assertIn('Audio omitted', str(encode(events, allowed_audio=frozenset())))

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
