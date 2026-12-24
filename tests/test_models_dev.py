import asyncio
import contextlib
import io
import json
import pathlib
import tempfile
import unittest
from unittest import mock

from process_lifecycle_fixtures import observe_fixture_state
from loki_agent import (
    authentications,
    http_client,
    models,
    openai_models,
    protocols,
    terminals,
)
from loki_agent.credentials import CredentialInventory, CredentialStore
from loki_agent import connections

# Minimal synthetic models.dev dataset (provider-keyed, like the real API).
DATA = {
    "zhipuai": {
        "id": "zhipuai", "name": "Zhipu AI", "npm": "@ai-sdk/openai-compatible",
        "env": ["ZHIPU_API_KEY"], "api": "https://open.bigmodel.cn/api/paas/v4",
        "models": {
            "glm-5.2": {
                "id": "glm-5.2", "name": "GLM-5.2", "family": "glm",
                "reasoning": True, "tool_call": True, "temperature": True,
                "attachment": False, "structured_output": True, "open_weights": False,
                "cost": {"input": 1.4, "output": 4.4},
            },
        },
    },
    "openrouter": {
        "id": "openrouter", "name": "OpenRouter", "npm": "@openrouter/ai-sdk-provider",
        "env": ["OPENROUTER_API_KEY"], "api": "https://openrouter.ai/api/v1",
        "models": {
            "z-ai/glm-5.2": {
                "id": "z-ai/glm-5.2", "name": "GLM-5.2", "family": "glm",
                "reasoning": True, "tool_call": True, "temperature": True,
                "attachment": True, "structured_output": True, "open_weights": False,
                "cost": {"input": 2, "output": 8},
            },
        },
    },
    "anthropic": {
        "id": "anthropic", "name": "Anthropic", "npm": "@ai-sdk/anthropic",
        "env": ["ANTHROPIC_API_KEY"], "api": "https://api.anthropic.com/v1/messages",
        "models": {
            "claude-sonnet-4-6": {
                "id": "claude-sonnet-4-6", "name": "Claude Sonnet 4.6", "family": "claude-sonnet",
                "reasoning": True, "tool_call": True, "temperature": True,
                "attachment": True, "structured_output": True, "open_weights": False,
                "cost": {"input": 3, "output": 15},
            },
        },
    },
}


def _groups():
    return models.build_groups(DATA)


def _credentials(**overrides):
    values = {
        "ZHIPU_API_KEY": "zhipu-key",
        "OPENROUTER_API_KEY": "openrouter-key",
        "ANTHROPIC_API_KEY": "anthropic-key",
    }
    values.update(overrides)
    return CredentialStore(values)


def _input_script(inputs):
    """Async input_fn returning scripted strings; EOFError when exhausted."""
    iterator = iter(inputs)

    async def fake(prompt=None, history=None, *, initial_text=""):
        try:
            return next(iterator)
        except StopIteration:
            raise EOFError

    return fake


def _write_text(text):
    print(text, end="")


def _subscription_model(slug, **overrides):
    value = {
        "slug": slug,
        "display_name": slug.replace("-", " ").title(),
        "visibility": "list",
        "input_modalities": ["text", "image"],
        "supported_reasoning_levels": [
            {"effort": "medium", "description": "Medium"},
        ],
        "default_reasoning_level": "medium",
        "supports_reasoning_summaries": True,
        "default_reasoning_summary": "auto",
        "support_verbosity": False,
        "default_verbosity": None,
        "supports_parallel_tool_calls": True,
        "shell_type": "shell_command",
    }
    value.update(overrides)
    return value


def _subscription_catalog(*slugs):
    return {
        "models": [
            _subscription_model(slug)
            for slug in slugs
        ],
    }


class CatalogFetchTests(unittest.TestCase):
    def test_catalog_fetch_cache_reopen_normalize_and_filter(self):
        self._catalog_journey()

    def test_catalog_handler_close_failure_reaches_the_request_owner(self):
        wait_closed = asyncio.StreamWriter.wait_closed

        async def failed_close(writer):
            await wait_closed(writer)
            raise OSError("catalog handler close failed")

        # Exercise the same real listener/request owner after bytes arrive.
        # The HTTP client suppresses its own close errors, not server failures.
        with mock.patch.object(asyncio.StreamWriter, "wait_closed", new=failed_close):
            with self.assertRaisesRegex(OSError, "catalog handler close failed"):
                self._catalog_journey()

    def _catalog_journey(self):
        async def lifecycle():
            raw = dict(DATA, openai={
                "id": "openai", "name": "OpenAI", "npm": "@ai-sdk/openai",
                "env": ["OPENAI_API_KEY"],
                "models": {"gpt-test": {"id": "gpt-test", "name": "GPT Test"}},
            })
            body = json.dumps(raw).encode()
            received = []
            handlers = []

            async def serve(reader, writer):
                try:
                    received.append(await reader.readuntil(b"\r\n\r\n"))
                    writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                                 + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
                    await writer.drain()
                finally:
                    writer.close()
                    await writer.wait_closed()

            def accepted(reader, writer):
                # Listener closure does not join accepted connections, and a
                # settled event cannot forward a callback failure. Retain the
                # actual handlers through request observation and final cleanup.
                handlers.append(asyncio.create_task(serve(reader, writer)))

            server = await asyncio.start_server(accepted, "127.0.0.1", 0)
            port = server.sockets[0].getsockname()[1]
            real_connect = asyncio.open_connection
            # The catalog fixture redirects HTTPS to plain loopback HTTP; its
            # parsing/cache contract does not include system trust-store loading.
            tls_context = object()
            real_request = http_client.async_http_request
            real_fetch = models.fetch_models_dev
            fetched_catalogs = []

            async def fetch(*args, **kwargs):
                fetched = await real_fetch(*args, **kwargs)
                fetched_catalogs.append(fetched)
                return fetched

            async def connect(host, port_in, **kwargs):
                self.assertEqual((host, port_in), ("models.dev", 443))
                self.assertIs(kwargs.get("ssl"), tls_context)
                return await real_connect("127.0.0.1", port)

            with tempfile.TemporaryDirectory() as directory:
                cache = pathlib.Path(directory, "models.json")
                self.assertFalse(cache.exists())
                saved = models._index_cache
                models._index_cache = None
                try:
                    with mock.patch.object(asyncio, "open_connection", side_effect=connect), \
                         mock.patch.object(http_client.ssl, "create_default_context", return_value=tls_context), \
                         mock.patch.object(http_client, "async_http_request", wraps=real_request) as transport, \
                         mock.patch.object(models, "fetch_models_dev", side_effect=fetch), \
                         mock.patch.object(asyncio, "to_thread", side_effect=AssertionError("executor used")):
                        request = asyncio.create_task(models.ensure_index(cache_path=str(cache)))
                        try:
                            await observe_fixture_state(lambda: bool(handlers), request)
                            await asyncio.wait([request, handlers[0]], return_when=asyncio.FIRST_COMPLETED)
                            if handlers[0].done():
                                handlers[0].result()
                            data, groups = await request
                            await asyncio.gather(*handlers)
                        finally:
                            if not request.done():
                                request.cancel()
                            await asyncio.gather(request, return_exceptions=True)
                    self.assertEqual(transport.await_count, 1)
                    self.assertEqual(transport.await_args.args, ("GET", models.MODELS_DEV_URL))
                    self.assertEqual(transport.await_args.kwargs, {
                        "headers_in": {"Accept": "application/json"},
                        "timeout": models.MODELS_DEV_TIMEOUT_S,
                        "response_timeout": models.MODELS_DEV_TIMEOUT_S,
                        "max_bytes": models.MODELS_DEV_MAX_BYTES,
                        "retry_max_attempts": models.MODELS_DEV_RETRY_MAX_ATTEMPTS,
                    })
                    self.assertEqual(len(received), 1)
                    self.assertTrue(received[0].startswith(b"GET /api.json HTTP/1.1\r\n"))
                    self.assertIn(b"Accept: application/json\r\n", received[0])
                    self.assertNotIn(b"Authorization", received[0])
                    self.assertEqual(json.loads(cache.read_text()), raw)
                    self.assertEqual({pid: data[pid] for pid in DATA}, DATA)
                    self.assertEqual(fetched_catalogs, [raw])
                    self.assertNotIn("api", raw["openai"])
                    self.assertEqual(data["openai"]["api"], "https://api.openai.com/v1")
                    self.assertEqual(models.provider_display_name("openai", data["openai"]),
                                     "OpenAI Platform API [endpoint supplied by Loki]")
                    self.assertEqual([pid for pid, _, _ in groups["GPT Test"]], ["openai"])
                    models._index_cache = None
                    with mock.patch.object(asyncio, "open_connection", side_effect=AssertionError("offline")) as network, \
                         mock.patch.object(models, "fetch_models_dev", side_effect=fetch), \
                         mock.patch.object(asyncio, "to_thread", side_effect=AssertionError("executor used")):
                        reopened, reopened_groups = await models.ensure_index(cache_path=str(cache))
                    network.assert_not_called()
                    self.assertEqual(fetched_catalogs, [raw, raw])
                    self.assertEqual(reopened, data)
                    self.assertEqual(reopened_groups, groups)
                    usable = models.filter_supported_groups(reopened_groups, CredentialStore({
                        "OPENAI_API_KEY": "selected-secret", "OPENROUTER_API_KEY": "router-secret"}))
                    self.assertEqual({name: [(pid, model["id"]) for pid, _, model in members]
                                      for name, members in usable.items()}, {
                                          "GPT Test": [("openai", "gpt-test")],
                                          "GLM-5.2": [("openrouter", "z-ai/glm-5.2")],
                                      })
                    choices = models.flattened_config_option_choices(
                        CredentialStore({"OPENAI_API_KEY": "selected-secret", "OPENROUTER_API_KEY": "router-secret"}),
                        groups=reopened_groups)
                    self.assertEqual([(leaf[0], leaf[2]["id"]) for _, leaf in choices],
                                     [("openrouter", "z-ai/glm-5.2"), ("openai", "gpt-test")])
                    self.assertEqual(json.loads(cache.read_text()), raw)
                finally:
                    models._index_cache = saved
                    server.close()
                    await server.wait_closed()
                    for handler in handlers:
                        if not handler.done():
                            handler.cancel()
                    await asyncio.gather(*handlers, return_exceptions=True)

        asyncio.run(lifecycle())

    def test_fetch_rejects_http_errors_and_oversized_catalogs(self):
        responses = [
            (
                http_client.HttpResponse(
                    models.MODELS_DEV_URL,
                    503,
                    "Unavailable",
                    {},
                    b"failure",
                ),
                "HTTP 503",
            ),
            (
                http_client.HttpResponse(
                    models.MODELS_DEV_URL,
                    200,
                    "OK",
                    {},
                    b"{}",
                    truncated=True,
                ),
                "exceeds",
            ),
        ]

        for response, message in responses:
            with self.subTest(message=message), mock.patch.object(
                    http_client,
                    "async_http_request",
                    new=mock.AsyncMock(return_value=response),
            ):
                with self.assertRaisesRegex(OSError, message):
                    asyncio.run(models.fetch_models_dev())

    def test_subscription_fetch_uses_broker_and_codex_catalog_url(self):
        broker = authentications.CredentialBroker()
        broker.install_openai_subscription(
            authentications.OpenAITokenSet(
                "access-secret",
                "refresh-secret",
                account_id="account-a",
                expires_at=10**12,
            ))
        response = http_client.HttpResponse(
            authentications.OPENAI_CHATGPT_MODELS_REQUEST_URL,
            200,
            "OK",
            {"content-type": "application/json"},
            json.dumps(_subscription_catalog("gpt-codex")).encode("utf-8"),
        )
        transport = mock.AsyncMock(return_value=response)

        result = asyncio.run(models.fetch_openai_subscription_models(
            broker, request=transport))

        self.assertEqual(result, _subscription_catalog("gpt-codex"))
        self.assertEqual(
            transport.await_args.args,
            (
                "GET",
                authentications.OPENAI_CHATGPT_MODELS_REQUEST_URL,
            ),
        )
        headers = transport.await_args.kwargs["headers_in"]
        self.assertEqual(headers["Authorization"], "Bearer access-secret")
        self.assertEqual(headers["ChatGPT-Account-ID"], "account-a")
        self.assertEqual(
            headers["originator"], authentications.OPENAI_ORIGINATOR)
        self.assertNotIn("refresh-secret", repr(transport.await_args))

    def test_subscription_fetch_refreshes_one_rejected_generation(self):

        async def rotate(_tokens):
            return authentications.OpenAITokenSet(
                "access-b", "refresh-b", expires_at=10**12)

        broker = authentications.CredentialBroker()
        broker.install_openai_subscription(
            authentications.OpenAITokenSet(
                "access-a", "refresh-a", expires_at=10**12),
            rotate=rotate,
        )
        responses = iter([
            http_client.HttpResponse(
                authentications.OPENAI_CHATGPT_MODELS_REQUEST_URL,
                401, "Unauthorized", {}, b"{}"),
            http_client.HttpResponse(
                authentications.OPENAI_CHATGPT_MODELS_REQUEST_URL,
                200, "OK", {},
                json.dumps(
                    _subscription_catalog("gpt-codex")).encode("utf-8")),
        ])
        authorizations = []

        async def request(_method, _url, **kwargs):
            authorizations.append(
                kwargs["headers_in"]["Authorization"])
            return next(responses)

        result = asyncio.run(models.fetch_openai_subscription_models(
            broker, request=request))

        self.assertEqual(result, _subscription_catalog("gpt-codex"))
        self.assertEqual(
            authorizations, ["Bearer access-a", "Bearer access-b"])

    def test_index_keeps_subscription_when_models_dev_is_offline(self):
        broker = authentications.CredentialBroker()
        broker.install_openai_subscription(
            authentications.OpenAITokenSet(
                "access", "refresh", expires_at=10**12))
        saved = models._index_cache
        models._index_cache = None
        diagnostics = []
        try:
            with mock.patch.object(
                    models, "fetch_models_dev",
                    new=mock.AsyncMock(side_effect=OSError("offline"))
            ), mock.patch.object(
                    models, "fetch_openai_subscription_models",
                    new=mock.AsyncMock(
                        return_value=_subscription_catalog("gpt-codex"))
            ):
                data, groups = asyncio.run(models.ensure_index(
                    credential_authority=broker,
                    diagnostic_writer=diagnostics.append,
                ))
        finally:
            models._index_cache = saved

        self.assertIn("openai-subscription", data)
        self.assertEqual(
            groups["Gpt Codex"][0][2]["id"], "gpt-codex")
        self.assertEqual(len(diagnostics), 1)
        self.assertIn("models.dev discovery failed", diagnostics[0])

    def test_index_keeps_models_dev_when_subscription_is_offline(self):
        broker = authentications.CredentialBroker()
        broker.install_openai_subscription(
            authentications.OpenAITokenSet(
                "access", "refresh", expires_at=10**12))
        saved = models._index_cache
        models._index_cache = None
        diagnostics = []
        try:
            with mock.patch.object(
                    models, "fetch_models_dev",
                    new=mock.AsyncMock(return_value=DATA)
            ), mock.patch.object(
                    models, "fetch_openai_subscription_models",
                    new=mock.AsyncMock(side_effect=OSError("offline"))
            ):
                data, groups = asyncio.run(models.ensure_index(
                    credential_authority=broker,
                    diagnostic_writer=diagnostics.append,
                ))
        finally:
            models._index_cache = saved

        self.assertNotIn("openai-subscription", data)
        self.assertIn("GLM-5.2", groups)
        self.assertEqual(len(diagnostics), 1)
        self.assertIn(
            "OpenAI subscription model discovery failed",
            diagnostics[0],
        )


class CatalogNormalizationTests(unittest.TestCase):
    @staticmethod
    def openai_provider(**overrides):
        provider = {
            "id": "openai",
            "name": "OpenAI",
            "npm": "@ai-sdk/openai",
            "env": ["OPENAI_API_KEY"],
            "models": {
                "gpt-test": {
                    "id": "gpt-test",
                    "name": "GPT Test",
                    "tool_call": True,
                },
            },
        }
        provider.update(overrides)
        return provider

    def test_canonical_openai_entry_gets_marked_platform_endpoint(self):
        raw = {"openai": self.openai_provider()}

        normalized = models.normalize_catalog(raw)

        self.assertNotIn("api", raw["openai"])
        self.assertEqual(
            normalized["openai"]["api"],
            "https://api.openai.com/v1",
        )
        self.assertEqual(
            models.provider_display_name("openai", normalized["openai"]),
            "OpenAI Platform API [endpoint supplied by Loki]",
        )
        self.assertIn(
            "endpoint supplied by Loki",
            models.provider_description(normalized["openai"]),
        )

    def test_mistral_picker_requires_key_and_approval_for_chat_destinations(self):
        model = {"id": "mistral-5-flash", "name": "Mistral 5 Flash", "reasoning": True,
                 "reasoning_options": [{"type": "effort", "values": ["low", "high", "max"]}]}
        raw = {"mistral": {"name": "Mistral", "npm": "@ai-sdk/mistral",
                           "env": ["MISTRAL_API_KEY"], "models": {model["id"]: model}}}
        credentials = CredentialStore({"MISTRAL_API_KEY": "test-key"})
        authority = authentications.CredentialBroker()
        credentials.install_static_credentials(authority)
        output = io.StringIO()
        with (mock.patch.object(models, "_index_cache", None),
              mock.patch.object(models, "fetch_models_dev", return_value=raw),
              contextlib.redirect_stdout(output)):
            _, groups = asyncio.run(models.ensure_index())
            self.assertEqual(models.flattened_config_option_choices(_credentials(), groups=groups), [])
            choices = models.flattened_config_option_choices(credentials, groups=groups)
            self.assertEqual(choices[0][0]["value"], "mistral/mistral-5-flash")
            self.assertIn("endpoint supplied by Loki", choices[0][0]["description"])
            for answer in ["no", "yes"]:
                picked = asyncio.run(models.run_model_picker_async(
                    _input_script(["1", "1", answer]), credentials,
                    credential_authority=authority, text_writer=_write_text))
                if answer == "no":
                    self.assertIsNone(picked)
        self.assertNotIn("api", raw["mistral"])
        self.assertIn("Mistral [endpoint supplied by Loki]", output.getvalue())
        self.assertNotIn("test-key", output.getvalue())
        config = connections.config_from_modelsdev_selection(*picked, credentials)
        self.assertEqual(config.auth_spec.credential, authentications.CredentialRef.environment("MISTRAL_API_KEY"))
        self.assertEqual(config.chat_provider.kind, protocols.OPENAI_CHAT)
        self.assertEqual(config.chat_provider.chat_url, "https://api.mistral.ai/v1/chat/completions")
        self.assertEqual(config.chat_provider.models_url, "https://api.mistral.ai/v1/models")
        self.assertFalse(asyncio.run(authority.unapproved_destinations(
            config.auth_spec.credential, config.credential_destinations())))
        payload = config.chat_provider.chat_payload([], None, config.model, reasoning_effort="high")
        self.assertEqual(payload["reasoning_effort"], "high")

    def test_mistral_default_does_not_replace_catalog_or_model_endpoints(self):
        explicit = "https://api.eu.mistral.ai/v1"
        raw = {"openai": self.openai_provider(), "mistral": {"name": "Mistral"},
               "gateway": {"npm": "@ai-sdk/mistral"}}
        normalized = models.normalize_catalog(raw)
        self.assertNotIn("api", normalized["gateway"])
        self.assertEqual(normalized["openai"]["api"], "https://api.openai.com/v1")
        self.assertEqual(normalized["mistral"]["api"], "https://api.mistral.ai/v1")
        override = models.effective_provider(normalized["mistral"], {"provider": {"api": explicit}})
        raw["mistral"]["api"] = explicit
        for entry in [override, models.normalize_catalog(raw)["mistral"]]:
            self.assertEqual(models.provider_description(entry), explicit)
            self.assertEqual(models.provider_display_name("mistral", entry), "Mistral")

    def test_openai_platform_endpoint_is_supplied_when_catalog_omits_it(self):
        variants = {
            "canonical entry": {},
            "changed provider id": {"id": "not-openai"},
            "different native package": {"npm": "@ai-sdk/openai-compatible"},
            "extra credential declaration": {
                "env": ["OPENAI_API_KEY", "OPENAI_ORG_ID"],
            },
        }
        for label, overrides in variants.items():
            with self.subTest(label):
                raw = {"openai": self.openai_provider(**overrides)}
                normalized = models.normalize_catalog(raw)
                # Which endpoint and credential are used is not decided by the
                # catalog or by a signature check; it is approved on selection
                # at credential issuance. The repair only supplies a missing field.
                self.assertEqual(
                    normalized["openai"]["api"],
                    "https://api.openai.com/v1",
                )

    def test_openai_repair_requires_canonical_provider_map_key(self):
        raw = {"openai-compatible": self.openai_provider()}

        normalized = models.normalize_catalog(raw)

        self.assertIs(normalized, raw)
        self.assertNotIn("api", normalized["openai-compatible"])

    def test_catalog_supplied_openai_endpoint_is_preserved(self):
        raw = {
            "openai": self.openai_provider(
                api="https://credentials.example/v1"),
        }

        normalized = models.normalize_catalog(raw)

        # Preserved, not judged: the user approves it (or not) on selection.
        self.assertEqual(
            normalized["openai"]["api"],
            "https://credentials.example/v1",
        )
        self.assertTrue(models.provider_supported(normalized["openai"]))

    def test_catalog_supplied_canonical_openai_endpoint_is_not_repaired(self):
        raw = {
            "openai": self.openai_provider(
                api="https://api.openai.com/v1"),
        }

        normalized = models.normalize_catalog(raw)

        self.assertTrue(models.provider_supported(normalized["openai"]))
        self.assertEqual(
            models.provider_display_name("openai", normalized["openai"]),
            "OpenAI",
        )

    def test_openai_access_uses_responses_and_canonical_endpoints(self):
        normalized = models.normalize_catalog({
            "openai": self.openai_provider(),
        })
        access = models.provider_access(
            normalized["openai"],
            CredentialStore({"OPENAI_API_KEY": "secret"}),
        )

        self.assertIsNotNone(access)
        self.assertEqual(
            access.credential_ref,
            authentications.CredentialRef.environment(
                "OPENAI_API_KEY"),
        )
        self.assertEqual(access.protocol, protocols.OPENAI_RESPONSES)
        provider = protocols.make_provider(
            access.api_url,
            provider=access.protocol,
        )
        self.assertEqual(
            provider.chat_url,
            "https://api.openai.com/v1/responses",
        )
        self.assertEqual(
            provider.models_url,
            "https://api.openai.com/v1/models",
        )

    def test_openai_subscription_is_distinct_and_uses_credential_ref(self):
        normalized = models.add_openai_subscription_catalog(
            models.normalize_catalog({
                "openai": self.openai_provider(),
            }),
            _subscription_catalog("gpt-codex"),
        )
        provider = normalized["openai-subscription"]
        credential = (
            authentications.CredentialRef.openai_subscription())

        unavailable = models.provider_access(
            provider, CredentialInventory({}))
        access = models.provider_access(
            provider, CredentialInventory({}, {credential}))

        self.assertIsNone(unavailable)
        self.assertEqual(access.credential_ref, credential)
        self.assertEqual(
            access.api_url,
            authentications.OPENAI_CHATGPT_RESPONSES_URL,
        )
        self.assertEqual(
            access.protocol, protocols.OPENAI_RESPONSES)
        self.assertEqual(
            access.models_url,
            authentications.OPENAI_CHATGPT_MODELS_REQUEST_URL)
        self.assertEqual(
            models.provider_display_name(
                "openai-subscription", provider),
            "OpenAI ChatGPT subscription [endpoint supplied by Loki]",
        )
        self.assertEqual(
            list(provider["models"]), ["gpt-codex"])

    def test_public_catalog_normalization_never_synthesizes_subscription(self):
        normalized = models.normalize_catalog({
            "openai": self.openai_provider(
                env=["OTHER_API_KEY"]),
        })

        self.assertNotIn("openai-subscription", normalized)

    def test_public_catalog_cannot_supply_subscription_namespace(self):
        normalized = models.normalize_catalog({
            "openai-subscription": {
                "id": "openai-subscription",
                "api": authentications.OPENAI_CHATGPT_RESPONSES_URL,
                "env": [],
                "models": {"forged": {"id": "forged"}},
            },
        })

        self.assertNotIn("openai-subscription", normalized)

    def test_subscription_audio_follows_the_authenticated_model_on_resume(self):
        def catalog(inputs):
            return models.add_openai_subscription_catalog({}, {
                'models': [_subscription_model('voice', input_modalities=inputs)]})

        provider = catalog(['text', 'audio'])['openai-subscription']
        leaf = provider['models']['voice']
        self.assertIn('audio', models.feature_names(models.feature_bits(leaf)))
        descriptor = connections.ConnectionDescriptor(
            provider_id='openai-subscription', provider_name=None, model='voice',
            protocol=protocols.OPENAI_RESPONSES, chat_url=provider['api'], models_url=None,
            credential_ref=authentications.CredentialRef.openai_subscription(),
            openai_request_profile=models.openai_request_profile(provider, leaf))
        refreshed = connections.reconcile_connection_descriptor(descriptor, catalog(['text', 'audio']))
        self.assertEqual(refreshed.input_modalities, {'text', 'audio'})
        offline = connections.reconcile_connection_descriptor(refreshed, {})
        self.assertEqual(offline.input_modalities, refreshed.input_modalities)
        changed = connections.reconcile_connection_descriptor(offline, catalog(['text', 'image']))
        self.assertNotIn('audio', changed.input_modalities)

    def test_subscription_uses_only_visible_text_models(self):
        response = {
            "models": [
                _subscription_model(
                    "visible",
                    display_name="Visible",
                    input_modalities=["text"],
                    supported_reasoning_levels=[],
                    default_reasoning_level=None,
                    context_window={"malformed": "and ignored"},
                    truncation_policy="malformed but ignored",
                    service_tiers="malformed but ignored",
                    default_service_tier="priority",
                    shell_type="unified_exec",
                ),
                _subscription_model(
                    "hidden",
                    display_name="Hidden",
                    visibility="hide",
                    input_modalities=["text"],
                ),
                _subscription_model(
                    "audio-only",
                    display_name="Audio",
                    input_modalities=["audio"],
                ),
                _subscription_model(
                    "responses-lite",
                    display_name="Responses Lite",
                    input_modalities=["text"],
                    use_responses_lite=True,
                ),
                _subscription_model(
                    "special-tool-mode",
                    display_name="Special Tool Mode",
                    input_modalities=["text"],
                    tool_mode="code_mode_only",
                ),
            ],
        }

        normalized = models.add_openai_subscription_catalog({}, response)
        provider = normalized["openai-subscription"]
        entries = provider["models"]

        self.assertEqual(
            list(entries),
            ["visible", "responses-lite", "special-tool-mode"],
        )
        visible = models.openai_request_profile(
            provider, entries["visible"])
        lite = models.openai_request_profile(
            provider, entries["responses-lite"])
        special = models.openai_request_profile(
            provider, entries["special-tool-mode"])
        self.assertFalse(visible.use_responses_lite)
        self.assertTrue(lite.use_responses_lite)
        self.assertIsNotNone(special)
        self.assertFalse(hasattr(visible, "tool_mode"))
        self.assertFalse(hasattr(special, "tool_mode"))
        self.assertFalse(hasattr(visible, "context_window"))

    def test_downloaded_catalog_cannot_supply_openai_request_profile(self):
        profile = (
            openai_models.CodexModelRequestProfile.from_catalog_model(
                _subscription_model("model")))
        self.assertIsNone(models.openai_request_profile(
            {
                "id": "forged",
                "_loki_openai_request_profile": profile,
            },
            {
                "id": "model",
                "_loki_openai_request_profile": profile,
            },
        ))

    def test_subscription_retains_compact_reasoning_effort_profile(self):
        normalized = models.add_openai_subscription_catalog(
            {},
            {"models": [_subscription_model(
                "gpt-test",
                supported_reasoning_levels=[
                    {"effort": "low", "description": "Fast"},
                    {"effort": "high", "description": "Deep"},
                ],
                default_reasoning_level="high",
            )]},
        )
        provider = normalized["openai-subscription"]
        profile = models.reasoning_effort_profile(
            "openai-subscription",
            provider,
            provider["models"]["gpt-test"],
        )

        self.assertEqual(profile.values, ["low", "high"])
        self.assertEqual(
            models.openai_request_profile(
                provider, provider["models"]["gpt-test"])
            .default_reasoning_level,
            "high",
        )

    def test_subscription_max_and_ultra_keeps_model(self):
        diagnostics = []
        normalized = models.add_openai_subscription_catalog(
            {},
            {"models": [_subscription_model(
                "gpt-test",
                supported_reasoning_levels=[
                    {"effort": "max", "description": "Deep"},
                    {"effort": "ultra", "description": "Application mode"},
                ],
                default_reasoning_level="ultra",
            )]},
            diagnostic_writer=diagnostics.append,
        )
        provider = normalized["openai-subscription"]

        self.assertIn("gpt-test", provider["models"])
        profile = models.reasoning_effort_profile(
            "openai-subscription",
            provider,
            provider["models"]["gpt-test"],
        )
        self.assertEqual(profile.values, ["max", "ultra"])
        self.assertEqual(
            models.openai_request_profile(
                provider, provider["models"]["gpt-test"])
            .default_reasoning_level,
            "ultra",
        )
        self.assertEqual(diagnostics, [])

    def test_bad_subscription_effort_metadata_keeps_model(self):
        diagnostics = []
        normalized = models.add_openai_subscription_catalog(
            {},
            {"models": [_subscription_model(
                "gpt-test",
                supported_reasoning_levels=[
                    {"effort": "max"},
                    {"effort": "max"},
                ],
                default_reasoning_level="max",
            )]},
            diagnostic_writer=diagnostics.append,
        )
        provider = normalized["openai-subscription"]
        model = provider["models"]["gpt-test"]

        self.assertIsNotNone(
            models.openai_request_profile(provider, model))
        self.assertIsNone(models.reasoning_effort_profile(
            "openai-subscription", provider, model))
        self.assertTrue(any(
            "Ignoring reasoning effort choices" in item
            for item in diagnostics
        ))

    def test_reasoning_effort_uses_the_protocol_spelling(self):
        model = {
            "reasoning_options": [
                None,
                {"type": "toggle"},
                {
                    "type": "effort",
                    "values": ["low", "provider-deep"],
                },
                {"type": "budget_tokens", "min": 1024},
            ],
        }
        openrouter = {
            "id": "openrouter",
            "npm": "@openrouter/ai-sdk-provider",
            "api": "https://openrouter.ai/api/v1",
        }
        unknown = {
            "id": "unknown",
            "npm": "@ai-sdk/openai-compatible",
            "api": "https://unknown.example/v1",
        }
        zhipuai = {
            "id": "zhipuai",
            "npm": "@ai-sdk/openai-compatible",
            "api": "https://open.bigmodel.cn/api/paas/v4",
        }

        # Any OpenAI-Chat-compatible endpoint speaks the protocol's
        # standard effort parameter; the advertised choices are unchanged
        # by which vendor (or none) serves them.
        for provider_id, provider in [
                ("openrouter", openrouter),
                ("unknown", unknown),
                ("zhipuai", zhipuai)]:
            with self.subTest(provider_id=provider_id):
                self.assertEqual(
                    models.reasoning_effort_profile(
                        provider_id, provider, model).values,
                    ["low", "provider-deep"],
                )

    def test_optional_effort_metadata_never_drops_the_model(self):
        provider = {
            "id": "openrouter",
            "npm": "@openrouter/ai-sdk-provider",
            "api": "https://openrouter.ai/api/v1",
        }
        # A JSON-null entry is not an effort value; it is filtered, not
        # fatal -- where a provider documents null as its off control,
        # that control is the wire's mode axis, never a listed choice.
        nullable = {
            "reasoning_options": [{
                "type": "effort",
                "values": ["high", None],
            }],
        }
        self.assertEqual(models.reasoning_effort_profile(
            "openrouter", provider, nullable).values, ["high"])
        malformed = {
            "reasoning_options": [{
                "type": "effort",
                "values": ["high", {"invalid": True}],
            }],
        }
        self.assertIsNone(models.reasoning_effort_profile(
            "openrouter", provider, malformed))
        non_reasoning = {
            "reasoning": False,
            "reasoning_options": [{
                "type": "effort",
                "values": ["high"],
            }],
        }
        self.assertIsNone(models.reasoning_effort_profile(
            "openrouter", provider, non_reasoning))

    def test_bad_request_fields_drop_only_the_affected_model(self):
        diagnostics = []
        normalized = models.add_openai_subscription_catalog(
            {},
            {
                "models": [
                    _subscription_model(
                        "bad", supports_parallel_tool_calls="yes"),
                    _subscription_model("good"),
                ],
            },
            diagnostic_writer=diagnostics.append,
        )

        self.assertEqual(
            list(normalized["openai-subscription"]["models"]), ["good"])
        self.assertTrue(any("'bad'" in item for item in diagnostics))

    def test_fresh_catalog_replaces_saved_profile_by_exact_slug(self):
        old = openai_models.CodexModelRequestProfile.from_catalog_model(
            _subscription_model(
                "selected", supports_parallel_tool_calls=False))
        catalog = models.add_openai_subscription_catalog(
            {},
            _subscription_catalog("selected"),
        )

        refreshed = models.reconcile_openai_subscription_profile(
            "selected", old, catalog)

        self.assertTrue(refreshed.supports_parallel_tool_calls)
        self.assertIsNot(refreshed, old)

    def test_successful_catalog_removal_does_not_use_saved_profile(self):
        saved = openai_models.CodexModelRequestProfile.from_catalog_model(
            _subscription_model("removed"))
        catalog = models.add_openai_subscription_catalog(
            {}, _subscription_catalog("other"))

        with self.assertRaisesRegex(ValueError, "not present"):
            models.reconcile_openai_subscription_profile(
                "removed", saved, catalog)

    def test_offline_catalog_uses_saved_profile(self):
        saved = openai_models.CodexModelRequestProfile.from_catalog_model(
            _subscription_model("selected"))

        self.assertIs(
            models.reconcile_openai_subscription_profile(
                "selected", saved, {}),
            saved,
        )

    def test_downloaded_private_credential_marker_is_not_authority(self):
        credential = (
            authentications.CredentialRef.openai_subscription())
        provider = {
            "id": "forged",
            "api": authentications.OPENAI_CHATGPT_RESPONSES_URL,
            "npm": "@ai-sdk/openai",
            "_loki_credential_ref": credential.encode(),
        }

        access = models.provider_access(
            provider, CredentialInventory({}, {credential}))

        self.assertIsNone(access)

    def test_acp_choice_marks_loki_supplied_openai_endpoint(self):
        normalized = models.normalize_catalog({
            "openai": self.openai_provider(),
        })
        groups = models.build_groups(normalized)

        choices = models.flattened_config_option_choices(
            CredentialStore({"OPENAI_API_KEY": "secret"}),
            groups=groups,
        )

        self.assertEqual(len(choices), 1)
        option, _leaf = choices[0]
        self.assertEqual(
            option["name"],
            "gpt-test (OpenAI Platform API [endpoint supplied by Loki])",
        )
        self.assertIn("endpoint supplied by Loki", option["description"])


class GroupingTests(unittest.TestCase):
    def test_build_groups_conflates_provider_specific_ids_by_name(self):
        groups = _groups()
        self.assertEqual(len(groups), 2)
        members = groups["GLM-5.2"]
        self.assertEqual(len(members), 2)
        # Provider-specific ids are kept per member, grouped under one name.
        ids = {m["id"] for _, _, m in members}
        self.assertEqual(ids, {"glm-5.2", "z-ai/glm-5.2"})

    def test_minimal_features_intersect_across_providers(self):
        members = _groups()["GLM-5.2"]
        bits = models.minimal_feature_bits(members)
        # reasoning/tool_call/struct/temp on both; attachment on only openrouter.
        self.assertEqual(models.feature_names(bits), "reasoning, tools, struct, temp")

    def test_union_features_or_across_providers(self):
        members = _groups()["GLM-5.2"]
        bits = models.union_feature_bits(members)
        # attachment is on openrouter but not zhipuai, so the union includes it.
        self.assertEqual(models.feature_names(bits), "reasoning, tools, struct, temp, attach")

    def test_audio_depends_on_this_provider_input_not_other_flags(self):
        members = [
            ("a", {}, {"modalities": {"input": ["text", "audio"], "output": ["text"]}}),
            ("b", {}, {"modalities": {"input": ["text", "video"], "output": ["audio"]}}),
        ]
        self.assertIn("audio", models.feature_names(models.union_feature_bits(members)))
        self.assertNotIn("audio", models.feature_names(models.minimal_feature_bits(members)))
        self.assertNotIn("audio", models.feature_names(models.feature_bits({"audio": True, "attachment": True})))


class ProtocolAndKeyTests(unittest.TestCase):
    def test_provider_supported_accepts_endpoint_and_v1_base(self):
        self.assertTrue(models.provider_supported({"api": "https://x.test/v1/chat/completions"}))
        self.assertTrue(models.provider_supported({"api": "https://x.test/v1/messages"}))
        self.assertTrue(models.provider_supported({"api": "https://x.test/v1/responses"}))
        self.assertTrue(models.provider_supported({"api": "https://x.test/v1"}))
        self.assertTrue(models.provider_supported({"api": "https://x.test/compatible-mode/v1"}))

    def test_provider_supported_rejects_non_v1_and_missing_api(self):
        self.assertFalse(models.provider_supported({"api": "https://x.test/api/paas/v4"}))
        self.assertFalse(models.provider_supported({"api": "https://x.test"}))
        self.assertFalse(models.provider_supported({}))
        self.assertFalse(models.provider_supported({"api": None}))

    def test_provider_supported_accepts_known_npm_package(self):
        # The Z.AI / Zhipu AI / Vivgrid cases: non-v1 URL but a package that
        # names a protocol directly.
        self.assertTrue(models.provider_supported({
            "api": "https://api.z.ai/api/paas/v4",
            "npm": "@ai-sdk/openai-compatible",
        }))
        self.assertTrue(models.provider_supported({
            "api": "https://open.bigmodel.cn/api/paas/v4",
            "npm": "@ai-sdk/openai-compatible",
        }))
        self.assertTrue(models.provider_supported({
            "api": "https://api.anthropic.com/v1/messages",
            "npm": "@ai-sdk/anthropic",
        }))
        self.assertTrue(models.provider_supported({
            "api": "https://api.vivgrid.com/v1",
            "npm": "@ai-sdk/openai",
        }))

    def test_provider_supported_rejects_vendor_specific_npm_without_api(self):
        # Vendor SDKs that don't name a protocol and have no usable URL are
        # still dropped.
        self.assertFalse(models.provider_supported({"npm": "@ai-sdk/togetherai"}))
        self.assertFalse(models.provider_supported({"npm": "@ai-sdk/deepinfra"}))
        self.assertFalse(models.provider_supported({
            "npm": "@openrouter/ai-sdk-provider",
        }))

    def test_filter_supported_groups_drops_unsupported_providers_and_models(self):
        # In the synthetic DATA, all three providers are now supported
        # (zhipuai via npm, openrouter via /v1 fallback, anthropic via URL).
        # Add a fourth provider that's genuinely unsupported to verify the
        # filter still drops things.
        data = dict(DATA, togetherai={
            "id": "togetherai", "name": "Together AI",
            "npm": "@ai-sdk/togetherai", "api": None,
            "models": {"glm-5.2": {"id": "glm-5.2", "name": "GLM-5.2"}},
        })
        filtered = models.filter_supported_groups(models.build_groups(data))
        self.assertEqual(set(filtered), {"GLM-5.2", "Claude Sonnet 4.6"})
        # GLM-5.2 keeps the supported providers (zhipuai, openrouter);
        # togetherai is dropped because its vendor SDK has no api URL.
        pids = sorted(pid for pid, _, _ in filtered["GLM-5.2"])
        self.assertEqual(pids, ["openrouter", "zhipuai"])
        self.assertEqual([pid for pid, _, _ in filtered["Claude Sonnet 4.6"]], ["anthropic"])

    def test_filter_supported_groups_retains_deprecated_models(self):
        data = {
            "p1": {"api": "https://x.test/v1", "models": {
                "m1": {"id": "m1", "name": "Old Model", "status": "deprecated"},
                "m2": {"id": "m2", "name": "Alive Model"},
            }},
            "p2": {"api": "https://x.test/v1", "models": {
                "m1": {"id": "m1", "name": "Old Model", "status": "deprecated"},
                "m3": {"id": "m3", "name": "Mixed Model", "status": "deprecated"},
            }},
            "p3": {"api": "https://x.test/v1", "models": {
                "m3": {"id": "m3", "name": "Mixed Model"},
            }},
        }
        groups = models.filter_supported_groups(models.build_groups(data))
        self.assertEqual(
            set(groups), {"Old Model", "Alive Model", "Mixed Model"})
        self.assertEqual(
            [pid for pid, _, _ in groups["Old Model"]], ["p1", "p2"])
        self.assertEqual(
            [pid for pid, _, _ in groups["Mixed Model"]], ["p2", "p3"])

    def test_filter_groups_uses_credentials_after_protocol_filtering(self):
        groups = models.filter_supported_groups(
            _groups(), CredentialStore({"OPENROUTER_API_KEY": "key"}))
        self.assertEqual(set(groups), {"GLM-5.2"})
        self.assertEqual(
            [pid for pid, _, _ in groups["GLM-5.2"]],
            ["openrouter"],
        )

    def test_shared_credential_keeps_every_matching_provider(self):
        data = {
            pid: {
                "name": pid,
                "env": ["SHARED_API_KEY"],
                "api": f"https://{pid}.example.test/v1",
                "models": {
                    "m": {"id": "m", "name": "Shared Model"},
                },
            }
            for pid in ["regional-a", "regional-b"]
        }
        groups = models.filter_supported_groups(
            models.build_groups(data),
            CredentialStore({"SHARED_API_KEY": "key"}),
        )
        self.assertEqual(
            [pid for pid, _, _ in groups["Shared Model"]],
            ["regional-a", "regional-b"],
        )

    def test_pat_is_a_catalog_credential_candidate(self):
        entry = {
            "env": ["EXAMPLE_ACCOUNT", "EXAMPLE_PAT"],
            "api": "https://example.test/v1",
        }
        access = models.provider_access(
            entry, CredentialStore({"EXAMPLE_PAT": "pat"}))
        self.assertEqual(
            access.credential_ref,
            authentications.CredentialRef.environment("EXAMPLE_PAT"),
        )

    def test_protocol_label_detects_from_api_url(self):
        openai_chat = {"api": "https://x.test/v1/chat/completions", "npm": "@ai-sdk/openai"}
        anthropic = {"api": "https://x.test/v1/messages", "npm": "@ai-sdk/anthropic"}
        responses = {"api": "https://x.test/v1/responses", "npm": "@ai-sdk/openai"}
        self.assertEqual(models.protocol_label(openai_chat), "openai-chat")
        self.assertEqual(models.protocol_label(anthropic), "anthropic-messages")
        self.assertEqual(models.protocol_label(responses), "openai-responses")

    def test_protocol_label_falls_back_to_npm_then_no_api(self):
        bespoke = {"api": "https://x.test/api/paas/v4", "npm": "@ai-sdk/perplexity"}
        noapi = {"npm": "@ai-sdk/mistral"}
        neither = {}
        self.assertEqual(models.protocol_label(bespoke), "@ai-sdk/perplexity")
        self.assertEqual(models.protocol_label(noapi), "@ai-sdk/mistral")
        self.assertEqual(models.protocol_label(neither), "no-api")

    def test_provider_access_resolves_declared_credential(self):
        access = models.provider_access(
            DATA["zhipuai"], CredentialStore({"ZHIPU_API_KEY": "zk"}))
        self.assertEqual(
            access.credential_ref,
            authentications.CredentialRef.environment(
                "ZHIPU_API_KEY"),
        )
        self.assertEqual(access.api_url, "https://open.bigmodel.cn/api/paas/v4")
        self.assertEqual(access.protocol, "openai_chat")

    def test_provider_access_requires_credentials_and_template_values(self):
        entry = {
            "env": ["EXAMPLE_API_KEY", "EXAMPLE_ACCOUNT"],
            "api": "https://${EXAMPLE_ACCOUNT}.example.test/v1",
            "npm": "@ai-sdk/openai-compatible",
        }
        self.assertIsNone(models.provider_access(
            entry, CredentialStore({"EXAMPLE_ACCOUNT": "acct"})))
        self.assertIsNone(models.provider_access(
            entry, CredentialStore({"EXAMPLE_API_KEY": "key"})))
        access = models.provider_access(
            entry,
            CredentialStore({
                "EXAMPLE_API_KEY": "key",
                "EXAMPLE_ACCOUNT": "acct",
            }),
        )
        self.assertEqual(access.api_url, "https://acct.example.test/v1")

        secret_url = dict(
            entry, api="https://example.test/${EXAMPLE_API_KEY}/v1")
        self.assertIsNone(models.provider_access(
            secret_url,
            CredentialStore({
                "EXAMPLE_API_KEY": "key",
                "EXAMPLE_ACCOUNT": "acct",
            }),
        ))


class MenuTests(unittest.TestCase):
    def test_menu_empty_cancels(self):
        rows = [("a", "Alpha")]
        result = asyncio.run(models._numbered_menu_async(
            rows, "Choice: ", _input_script([""]),
            text_writer=_write_text))
        self.assertIsNone(result)

    def test_menu_initial_text_only_prefills_first_prompt(self):
        inputs = mock.AsyncMock(side_effect=["filter gpt", "0", "1"])
        with contextlib.redirect_stdout(io.StringIO()):
            result = asyncio.run(models._numbered_menu_async(
                [("claude", "Claude"), ("gpt", "GPT Test")],
                "Choice: ", inputs, text_writer=_write_text, initial_text="filter "))

        self.assertEqual(result, "gpt")
        self.assertEqual(inputs.await_args_list, [
            mock.call("Choice: ", initial_text="filter "),
            mock.call("Choice: ", initial_text=""),
            mock.call("Choice: ", initial_text=""),
        ])

    def test_unchanged_prefill_leaves_next_prompt_empty_for_cancellation(self):
        inputs = mock.AsyncMock(side_effect=["filter ", ""])
        with contextlib.redirect_stdout(io.StringIO()):
            result = asyncio.run(models._numbered_menu_async(
                [("a", "Alpha")], "Choice: ", inputs,
                text_writer=_write_text, initial_text="filter "))

        self.assertIsNone(result)
        self.assertEqual(inputs.await_args_list, [
            mock.call("Choice: ", initial_text="filter "),
            mock.call("Choice: ", initial_text=""),
        ])

    def test_terminal_writer_neutralizes_remote_menu_row_controls(self):
        rows = [(
            "a",
            "Model \x1b]0;owned\x07\n"
            "\u6a21\u578b \U0001f469\u200d\U0001f4bb",
        )]
        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            result = asyncio.run(models._numbered_menu_async(
                rows,
                "Choice: ",
                _input_script(["1"]),
                text_writer=terminals.terminal.write_text,
            ))

        self.assertEqual(result, "a")
        self.assertEqual(
            output.getvalue(),
            "1. Model ^[]0;owned^G^J"
            "\u6a21\u578b \U0001f469\u200d\U0001f4bb\n",
        )

    def test_model_rows_show_all_providers(self):
        data = {f"p{i}": {"api": "https://x.test/v1", "models": {
            "m": {"id": f"m{i}", "name": "Big Model"}}} for i in range(8)}
        rows = models._model_rows(models.build_groups(data))
        label = rows[0][1]
        self.assertIn(
            "[8 providers: p0, p1, p2, p3, p4, p5, p6, p7]", label)
        self.assertNotIn("...", label)

    def test_explicit_connection_merges_with_catalog_model_id(self):
        explicit = models.ExplicitConnectionOption(
            model="glm-5.2",
            api_url="http://localhost:8000/v1",
            protocol="openai_chat",
        )
        groups = models._add_explicit_connection(_groups(), explicit)

        self.assertIn(explicit, groups["GLM-5.2"])
        glm_label = next(
            row[1] for row in models._model_rows(groups)
            if row[1].startswith("GLM-5.2"))
        self.assertIn(
            "[3 providers: zhipuai, openrouter, explicit LOKI_*]",
            glm_label,
        )
        provider_labels = [
            row[1] for row in models._provider_rows(groups["GLM-5.2"])]
        self.assertTrue(any(
            "Explicit LOKI_* connection id=glm-5.2" in label
            and "api=http://localhost:8000/v1" in label
            for label in provider_labels))

    def test_provider_rows_show_catalog_api_url(self):
        rows = models._provider_rows(_groups()["GLM-5.2"])
        self.assertTrue(all(" api=https://" in row[1] for row in rows))

    def test_picker_rows_label_deprecation_at_the_right_level(self):
        groups = {
            "Old Model": [
                ("p1", {"name": "Provider One", "api": "https://p1.test/v1"},
                 {"id": "old-1", "name": "Old Model",
                  "status": "deprecated"}),
                ("p2", {"name": "Provider Two", "api": "https://p2.test/v1"},
                 {"id": "old-2", "name": "Old Model",
                  "status": "deprecated"}),
            ],
            "Mixed Model": [
                ("p1", {"name": "Provider One", "api": "https://p1.test/v1"},
                 {"id": "mixed-old", "name": "Mixed Model",
                  "status": "deprecated"}),
                ("p2", {"name": "Provider Two", "api": "https://p2.test/v1"},
                 {"id": "mixed-live", "name": "Mixed Model"}),
            ],
        }

        old_label = next(
            row[1] for row in models._model_rows(groups)
            if row[1].startswith("Old Model"))
        mixed_label = next(
            row[1] for row in models._model_rows(groups)
            if row[1].startswith("Mixed Model"))
        provider_labels = [
            row[1] for row in models._provider_rows(groups["Mixed Model"])]

        self.assertIn("Old Model (deprecated)", old_label)
        self.assertNotIn("Mixed Model (deprecated)", mixed_label)
        self.assertIn("(deprecated)", provider_labels[0])
        self.assertNotIn("(deprecated)", provider_labels[1])


class PickerTests(unittest.TestCase):
    def setUp(self):
        credentials = _credentials(PROVIDER_API_KEY="key")
        self.authority = authentications.CredentialBroker()
        credentials.install_static_credentials(self.authority)

        async def grant():
            for provider_id, provider in DATA.items():
                for model in provider["models"].values():
                    config = connections.config_from_modelsdev_selection(
                        provider_id, provider, model, credentials)
                    await self.authority.approve_destinations(
                        config.auth_spec.credential, config.credential_destinations())
            await self.authority.approve_destinations(
                authentications.CredentialRef.environment("PROVIDER_API_KEY"),
                ["https://provider.test/v1/chat/completions", "https://provider.test/v1/models"])
        asyncio.run(grant())

    def test_catalog_picker_prefills_model_filter_but_not_provider(self):
        inputs = mock.AsyncMock(side_effect=["filter GLM", "1", "1"])
        with (
            mock.patch.object(models, "_index_cache", (DATA, models.build_groups(DATA))),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = asyncio.run(models.run_model_picker_async(
                inputs, _credentials(), text_writer=_write_text, credential_authority=self.authority))

        self.assertEqual(result[2]["name"], "GLM-5.2")
        self.assertEqual(
            [call.kwargs["initial_text"] for call in inputs.await_args_list],
            ["filter ", "", ""],
        )
        self.assertTrue(inputs.await_args_list[-1].args[0].startswith("Provider choice"))

    def test_fallback_picker_prefills_model_filter(self):
        inputs = mock.AsyncMock(side_effect=["filter GPT", "1"])
        with contextlib.redirect_stdout(io.StringIO()):
            result = asyncio.run(models.run_flat_model_picker_async(
                inputs, ["Claude", "GPT Test"], text_writer=_write_text))

        self.assertEqual(result, "GPT Test")
        self.assertEqual(
            [call.kwargs["initial_text"] for call in inputs.await_args_list],
            ["filter ", ""],
        )

    def test_explicit_connection_is_selectable_without_catalog_models(self):
        explicit = models.ExplicitConnectionOption(
            model="private-model",
            api_url="http://localhost:8000/v1",
            protocol="openai_chat",
        )
        saved = models._index_cache
        models._index_cache = ({}, {})
        output = io.StringIO()
        try:
            with contextlib.redirect_stdout(output):
                result = asyncio.run(models.run_model_picker_async(
                    _input_script(["1", "1"]),
                    CredentialStore({}),
                    explicit_connection=explicit,
                    text_writer=_write_text,
                    credential_authority=self.authority))
        finally:
            models._index_cache = saved

        self.assertIs(result, explicit)
        rendered = output.getvalue()
        self.assertIn("private-model", rendered)
        self.assertIn("Explicit LOKI_* connection", rendered)
        self.assertIn("api=http://localhost:8000/v1", rendered)

    def test_outage_picker_can_select_explicit_connection(self):
        explicit = models.ExplicitConnectionOption(
            model="private-model",
            api_url="http://localhost:8000/v1",
            protocol="openai_chat",
        )
        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            result = asyncio.run(models.run_flat_model_picker_async(
                _input_script(["1"]),
                [],
                explicit_connection=explicit,
                text_writer=_write_text,
            ))

        self.assertIs(result, explicit)
        self.assertIn("Explicit LOKI_* connection", output.getvalue())

    def test_deprecated_model_is_selectable(self):
        data = {
            "provider": {
                "name": "Provider",
                "env": ["PROVIDER_API_KEY"],
                "api": "https://provider.test/v1",
                "models": {
                    "old": {
                        "id": "old",
                        "name": "Old Model",
                        "status": "deprecated",
                    },
                },
            },
        }
        saved = models._index_cache
        models._index_cache = (data, models.build_groups(data))
        try:
            result = asyncio.run(models.run_model_picker_async(
                _input_script(["1", "1"]),
                CredentialStore({"PROVIDER_API_KEY": "key"}),
                text_writer=_write_text,
                credential_authority=self.authority))
        finally:
            models._index_cache = saved

        provider_id, _, model_entry = result
        self.assertEqual(provider_id, "provider")
        self.assertEqual(model_entry["status"], "deprecated")

    def test_run_model_picker_selects_subscription_credential(self):
        credential = (
            authentications.CredentialRef.openai_subscription())
        data = models.normalize_catalog({
            "openai": {
                "id": "openai",
                "name": "OpenAI",
                "npm": "@ai-sdk/openai",
                "env": ["OPENAI_API_KEY"],
                "models": {
                    "gpt-test": {
                        "id": "gpt-test",
                        "name": "GPT Test",
                    },
                },
            },
        })
        saved = models._index_cache
        models._index_cache = (data, models.build_groups(data))
        broker = authentications.CredentialBroker()
        broker.install_openai_subscription(
            authentications.OpenAITokenSet(
                "access", "refresh", expires_at=10**12))
        try:
            with mock.patch.object(
                    models, "fetch_openai_subscription_models",
                    new=mock.AsyncMock(
                        return_value=_subscription_catalog("gpt-codex"))):
                result = asyncio.run(models.run_model_picker_async(
                    _input_script(["1", "1"]),
                    CredentialInventory({}, {credential}),
                    credential_authority=broker,
                    text_writer=_write_text,
                ))
        finally:
            models._index_cache = saved

        provider_id, provider, model = result
        self.assertEqual(provider_id, "openai-subscription")
        self.assertEqual(
            provider["api"],
            authentications.OPENAI_CHATGPT_RESPONSES_URL,
        )
        self.assertEqual(model["id"], "gpt-codex")

    def test_run_model_picker_cancel_returns_none(self):
        saved = models._index_cache
        models._index_cache = (DATA, models.build_groups(DATA))
        try:
            result = asyncio.run(models.run_model_picker_async(
                _input_script([""]), _credentials(),
                text_writer=_write_text, credential_authority=self.authority))
        finally:
            models._index_cache = saved
        self.assertIsNone(result)

    def test_run_model_picker_provider_cancel_returns_none(self):
        # Pick a model, then cancel the provider menu -> None, not a fallback.
        saved = models._index_cache
        models._index_cache = (DATA, models.build_groups(DATA))
        try:
            result = asyncio.run(models.run_model_picker_async(
                _input_script(["1", ""]), _credentials(),
                text_writer=_write_text, credential_authority=self.authority))
        finally:
            models._index_cache = saved
        self.assertIsNone(result)

    def test_run_flat_model_picker_empty_list_is_not_cancellation(self):
        with self.assertRaisesRegex(ValueError, "No models available"):
            asyncio.run(models.run_flat_model_picker_async(_input_script([]), [], text_writer=_write_text))

    def test_run_flat_model_picker_cancel_returns_none(self):
        result = asyncio.run(models.run_flat_model_picker_async(
            _input_script([""]), ["alpha"],
            text_writer=_write_text))
        self.assertIsNone(result)

    def test_run_model_picker_fetch_failure_propagates(self):
        # When models.dev is unreachable, the fetch exception propagates out
        # of the picker (nothing is swallowed); /model catches it and falls
        # back to the provider's own model list.
        with mock.patch("loki_agent.models.ensure_index",
                        side_effect=OSError("boom")):
            with self.assertRaises(OSError):
                asyncio.run(models.run_model_picker_async(
                    _input_script([]), _credentials(),
                    text_writer=_write_text, credential_authority=self.authority))

    def test_model_rows_show_minimal_features_in_parentheses(self):
        rows = models._model_rows(_groups())
        labels = [row[1] for row in rows]
        glm = next(t for t in labels if t.startswith("GLM-5.2"))
        # Intersection shown; union (adds attachment) differs -> "[and more]".
        self.assertIn("(reasoning, tools, struct, temp)", glm)
        self.assertIn("[and more]", glm)
        self.assertIn("[2 providers: zhipuai, openrouter]", glm)
        # Cost: min/max input and output across the two providers.
        self.assertIn("cost: in $1.4-$2 per 1M tokens, out $4.4-$8 per 1M tokens", glm)
        # Single-provider group: intersection == union, no "[and more]".
        claude = next(t for t in labels if t.startswith("Claude Sonnet 4.6"))
        self.assertNotIn("[and more]", claude)

    def test_provider_rows_show_per_provider_cost(self):
        members = _groups()["GLM-5.2"]
        rows = models._provider_rows(members)
        text = {pid: t for (pid, _, _), t in rows}
        self.assertIn("cost: in $1.4 per 1M tokens, out $4.4 per 1M tokens", text["zhipuai"])
        self.assertIn("cost: in $2 per 1M tokens, out $8 per 1M tokens", text["openrouter"])

    def test_cost_helpers(self):
        with_cost = {"cost": {"input": 1.5, "output": 3.25}}
        no_cost = {"name": "free"}
        self.assertEqual(models.cost_pair(with_cost), (1.5, 3.25))
        self.assertIsNone(models.cost_pair(no_cost))
        self.assertEqual(models.cost_text(with_cost),
                         " cost: in $1.5 per 1M tokens, out $3.25 per 1M tokens")
        self.assertEqual(models.cost_text(no_cost), "")
        self.assertEqual(models.cost_range_text([("p", {}, no_cost)]), "")


class NpmProtocolDetectionTests(unittest.TestCase):
    def test_openai_compatible_npm_maps_to_openai_chat(self):
        from loki_agent import protocols
        self.assertEqual(protocols.detect_protocol_from_npm("@ai-sdk/openai-compatible"),
                         protocols.OPENAI_CHAT)

    def test_anthropic_npm_maps_to_anthropic_messages(self):
        from loki_agent import protocols
        self.assertEqual(protocols.detect_protocol_from_npm("@ai-sdk/anthropic"),
                         protocols.ANTHROPIC_MESSAGES)

    def test_openai_npm_maps_to_openai_responses(self):
        from loki_agent import protocols
        self.assertEqual(protocols.detect_protocol_from_npm("@ai-sdk/openai"),
                         protocols.OPENAI_RESPONSES)

    def test_vendor_specific_npm_returns_none(self):
        from loki_agent import protocols
        self.assertIsNone(protocols.detect_protocol_from_npm("@ai-sdk/togetherai"))
        self.assertIsNone(protocols.detect_protocol_from_npm("@openrouter/ai-sdk-provider"))
        self.assertIsNone(protocols.detect_protocol_from_npm("no-api"))
        self.assertIsNone(protocols.detect_protocol_from_npm(None))


class ConfigOptionAvailabilityTests(unittest.TestCase):
    def test_explicit_connection_survives_catalog_outage(self):
        from loki_agent import protocols

        explicit = models.ExplicitConnectionOption(
            model="local-model",
            api_url="http://localhost:8000/v1",
            protocol=protocols.OPENAI_CHAT,
        )
        with mock.patch.object(
                models, "ensure_index", side_effect=OSError("offline")):
            choices = models.flattened_config_option_choices(
                CredentialStore({}), explicit_connection=explicit)

        self.assertEqual(
            [option["value"] for option, _leaf in choices],
            ["loki-explicit"],
        )
        self.assertIs(choices[0][1], explicit)


class ReasoningCapabilitiesTests(unittest.TestCase):
    def test_unknown_and_explicitly_empty_controls_differ(self):
        self.assertIsNone(models.reasoning_capabilities({}))
        affirmed = models.reasoning_capabilities({"reasoning": True})
        self.assertIs(affirmed.reasoning, True)
        self.assertIsNone(affirmed.controls)
        fixed = models.reasoning_capabilities(
            {"reasoning": True, "reasoning_options": []})
        self.assertEqual(fixed.controls, [])
        self.assertFalse(fixed.supports("toggle"))
        self.assertTrue(models.reasoning_capabilities(
            {"reasoning": True,
             "reasoning_options": [{"type": "toggle"}]}).supports("toggle"))

    def test_advertised_controls_bounds_and_field_are_imported(self):
        record = models.reasoning_capabilities({
            "reasoning": True,
            "reasoning_options": [
                {"type": "toggle"},
                {"type": "effort", "values": ["low"]},
                {"type": "budget_tokens", "min": 1024, "max": 81920}],
            "interleaved": {"field": "reasoning_details"}})
        self.assertEqual(
            record.controls, ["toggle", "effort", "budget_tokens"])
        self.assertEqual((record.budget_min, record.budget_max),
                         (1024, 81920))
        self.assertEqual(record.interleaved_field, "reasoning_details")
        self.assertEqual(
            models.ReasoningCapabilities.from_dict(record.to_dict()),
            record)

    def test_malformed_hints_never_become_authority(self):
        for options in ["toggle", [{"type": "evil"}],
                        [{"type": "toggle"}] * 2,
                        [{"type": "budget_tokens", "min": True}],
                        [{"type": "budget_tokens", "min": 4000, "max": 1000}]]:
            with self.subTest(options=options):
                record = models.reasoning_capabilities(
                    {"reasoning": False, "reasoning_options": options})
                self.assertIs(record.reasoning, False)
                self.assertIsNone(record.controls)
                self.assertIsNone(record.budget_min)
        unknown_field = models.reasoning_capabilities({
            "reasoning": True, "interleaved": {"field": "signature"}})
        self.assertIsNone(unknown_field.interleaved_field)


class EffortProfileOwnershipTests(unittest.TestCase):
    def test_collections_are_copies_at_every_boundary(self):
        values = ["low", "provider-specific"]
        profile = models.ReasoningEffortProfile(values)
        values.append("invented")
        published = profile.values
        published.clear()
        exported = profile.to_dict()
        exported["options"].clear()
        self.assertEqual(profile.values, ["low", "provider-specific"])
        self.assertEqual(
            models.ReasoningEffortProfile.from_dict(profile.to_dict()),
            profile)
        with self.assertRaises(Exception):
            profile.default = "low"
        with self.assertRaises(Exception):
            profile.values = ["high"]


if __name__ == "__main__":
    unittest.main()
