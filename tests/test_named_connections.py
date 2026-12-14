import configparser
import json
import unittest
from unittest import mock

from loki_agent import authentications, connections, credential_supervisors, credentials, openai_models, settings


def decode(text):
    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str
    parser.read_string(text)
    return settings.from_parser(parser)


PRIMARY = """[connection.primary]
model = exact-wire-id
protocol = openai_chat
chat_url = https://provider.example/v1/chat/completions
"""


class NamedGrants(unittest.IsolatedAsyncioTestCase):
    async def test_only_exact_declared_pairs_are_granted_for_the_snapshot(self):
        first = PRIMARY + 'credential_ref = env:USER_KEY\n'
        second = first.replace('primary', 'other').replace('provider.example', 'second.example')
        text = first + second + 'models_url = https://second.example/discover\n'
        parser = configparser.ConfigParser(interpolation=None)
        parser.read_string(text)
        store = credentials.CredentialStore({'USER_KEY': 'secret', 'OTHER_KEY': 'different'})
        supervisor = credential_supervisors.CredentialSupervisor(store)
        with mock.patch.object(settings, 'load_settings', return_value=settings.from_parser(parser)) as load:
            for _ in range(2):
                delegation = await supervisor.delegate()
                await delegation.close()
            load.assert_awaited_once()
        broker = supervisor.broker
        config = decode(text)
        config.check_routing(broker)
        with self.assertRaises(settings.SettingsError):
            decode(first).check_routing(broker)
        ref = authentications.CredentialRef.environment('USER_KEY')
        for descriptor in config.named_connections.values():
            self.assertEqual(await broker.unapproved_destinations(ref, [descriptor.chat_url]), [])
        lease = await broker.lease(ref, 'https://second.example/discover')
        self.assertEqual(lease.value, 'secret')
        with self.assertRaises(authentications.CredentialUnavailable):
            await broker.lease(ref, 'https://provider.example/v1/models')
        with self.assertRaises(authentications.CredentialUnavailable):
            await broker.lease(authentications.CredentialRef.environment('OTHER_KEY'),
                               config.named_connections['primary'].chat_url)


class NamedConnections(unittest.TestCase):
    def test_explicit_identity_ignores_environment_and_missing_credential(self):
        with mock.patch.dict('os.environ', {
                'LOKI_MODEL': 'wrong-model', 'LOKI_PROVIDER': 'anthropic_messages',
                'LOKI_API_BASE': 'https://other.example', 'LOKI_AUTH_HEADER': 'Wrong-Header'}):
            descriptor = decode(PRIMARY + """credential_ref = env:UNAVAILABLE_KEY
provider_id = private
stream = true
max_tokens = 2048
context_capacity = 16000
""").named_connections['primary']
            config = connections.config_from_named_connection(descriptor)
        self.assertEqual(config.model, 'exact-wire-id')
        self.assertEqual(config.chat_provider.kind, 'openai_chat')
        self.assertEqual(config.chat_provider.chat_url, 'https://provider.example/v1/chat/completions')
        self.assertEqual(config.chat_provider.provider_id, 'private')
        self.assertEqual(config.auth_spec.credential.encode(), 'env:UNAVAILABLE_KEY')
        self.assertEqual(config.auth_spec.scheme, 'bearer')
        self.assertIsNone(descriptor.models_url)
        self.assertEqual(config.context_capacity.tokens, 16000)
        self.assertEqual(config.chat_provider.max_tokens, 2048)
        self.assertTrue(config.stream)

    def test_no_implicit_credential_or_discovery_grant(self):
        descriptor = decode(PRIMARY).named_connections['primary']
        self.assertIsNone(connections.config_from_named_connection(descriptor).auth_spec)
        self.assertIsNone(descriptor.models_url)

    def test_rejects_reinterpreted_endpoints_even_without_credentials(self):
        for url in ['https://provider.example/v1', 'https://provider.example/v1/messages',
                    'https://secret@provider.example/v1/chat/completions',
                    'https://provider.example/v1/chat/completions#fragment',
                    'file://provider.example/v1/chat/completions']:
            with self.subTest(url=url), self.assertRaises(settings.SettingsError):
                decode(PRIMARY.replace('https://provider.example/v1/chat/completions', url))

    def test_rejects_invalid_authentication_and_malformed_fields(self):
        for option in ['credential = literal', 'credential_env = EXAMPLE_KEY', 'credential_ref = env:HOME',
                       'credential_ref = mcp-http:example', 'credential_ref = unknown:whatever',
                       'credential_ref = anthropic-subscription:other', 'auth_scheme = bearer',
                       'credential_ref = env:EXAMPLE_KEY\nauth_scheme = custom',
                       'credential_ref = env:EXAMPLE_KEY\nauth_scheme = openai-subscription',
                       'auth_header = X-Key', 'max_tokens = 0', 'stream = sometimes',
                       'openai_request_profile = {}', 'models_url = not-a-url', 'context_capacity = -1',
                       'model_id = misspelling', 'prompt_cache =', 'provider_id = first\n  second']:
            with self.subTest(option=option), self.assertRaises(settings.SettingsError):
                decode(PRIMARY + option)
        for protocol in ['auto', 'dummy', '']:
            with self.subTest(protocol=protocol), self.assertRaises(settings.SettingsError):
                decode(PRIMARY.replace('openai_chat', protocol))

    def test_subscription_requires_matching_identity_profile_and_destinations(self):
        profile = openai_models.CodexModelRequestProfile.from_catalog_model({})
        text = f"""[connection.subscription]
model = subscription-model
protocol = openai_responses
provider_id = openai-subscription
credential_ref = openai-subscription:openai
chat_url = {authentications.OPENAI_CHATGPT_RESPONSES_URL}
openai_request_profile = {json.dumps(profile.to_dict())}
"""
        descriptor = decode(text).named_connections['subscription']
        config = connections.config_from_named_connection(descriptor)
        self.assertEqual(config.chat_provider.models_url, authentications.OPENAI_CHATGPT_MODELS_REQUEST_URL)
        self.assertEqual(config.chat_provider.openai_request_profile, profile)
        for invalid in [text + 'models_url = https://other.example/models',
                        text.replace(authentications.OPENAI_CHATGPT_RESPONSES_URL, 'https://other.example/responses'),
                        text.partition('openai_request_profile')[0],
                        text.replace('openai-subscription:openai', 'env:EXAMPLE_KEY')]:
            with self.subTest(invalid=invalid), self.assertRaises(settings.SettingsError):
                decode(invalid)

    def test_forward_references_and_ordered_selection(self):
        configured = decode("""[selection.auxiliary]
candidate.1 = primary
candidate.0 = backup
fallback = main
[selection.explore]
inherit = main
""" + PRIMARY + PRIMARY.replace('primary', 'backup').replace('exact-wire-id', 'another'))
        self.assertEqual(configured.selections['auxiliary'].candidates, ['backup', 'primary'])
        self.assertEqual(configured.selections['auxiliary'].fallback, 'main')
        self.assertEqual(configured.selections['webfetch'].fallback, 'auxiliary')
        self.assertEqual(configured.selections['explore'].fallback, 'main')
        self.assertEqual(configured.selections['compaction'].fallback, 'main')
        self.assertIsNone(configured.selections['main'].fallback)

    def test_rejects_invalid_chains_including_implicit_cycles(self):
        for body in ['inherit = explore', 'inherit = main', 'inherit = missing', 'inherit =',
                     'candidate.0 = primary\nfallback = webfetch',
                     'candidate.0 = primary\ninherit = auxiliary', 'candidate.0 = missing',
                     'candidate.0 = primary\ncandidate.1 = primary', 'candidate.01 = primary',
                     'candidate.1 = primary', 'candidate = primary', 'fallback = auxiliary',
                     'candidate.0 = primary\nfallbak = auxiliary', '']:
            with self.subTest(body=body), self.assertRaises(settings.SettingsError):
                decode(PRIMARY + '[selection.main]\n' + body)
        with self.assertRaises(settings.SettingsError):
            decode(PRIMARY + '[selection.unknown]\ninherit = main')
