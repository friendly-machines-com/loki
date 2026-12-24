import configparser
import unittest
from unittest import mock

from loki_agent import acp_worker, connections, loki, selections, sessions, settings


POLICY = '''[connection.first]
model = one
chat_url = https://one.example/v1/chat/completions
protocol = openai_chat
[connection.next]
model = two
chat_url = https://two.example/v1/messages
protocol = anthropic_messages
[connection.locked]
model = unavailable
protocol = openai_chat
chat_url = https://missing.example/v1/chat/completions
credential_ref = env:MISSING_KEY
[selection.main]
candidate.0 = first
candidate.1 = next
[selection.auxiliary]
candidate.0 = locked
candidate.1 = next
fallback = main
'''


def routes(text=POLICY):
    parser = configparser.ConfigParser(interpolation=None)
    parser.read_string(text)
    return selections.Routes(settings.from_parser(parser))


class HelperTests(unittest.IsolatedAsyncioTestCase):
    async def test_helper_snapshot_is_distinct_from_main_and_shared_by_purpose(self):
        selected = routes()
        main = selected.effective_config('main')
        session = sessions.Session(runtime_config=main, routes=selected)
        self.enterContext(mock.patch.object(loki, '_DEFAULT_SESSION', session))
        with mock.patch.object(loki.model_requests, 'async_chat_completion', return_value=None) as request:
            await loki.run_toolless_completion_async([])
        helper = request.await_args.kwargs['context'].config
        self.assertEqual(helper.model, 'two')
        self.assertEqual(helper.chat_provider.kind, 'anthropic_messages')
        self.assertIs(loki.current_config(), main)
        manager = mock.Mock()
        manager.run_background_exec = mock.AsyncMock()
        with mock.patch.object(loki, 'current_job_manager', return_value=manager):
            await loki.run_agent_async('task', 'prompt', run_in_background=True)
        launch = manager.run_background_exec.await_args.kwargs
        self.assertEqual(launch['env']['LOKI_API_BASE'], helper.chat_provider.chat_url)
        self.assertEqual(launch['env']['LOKI_MODEL'], helper.model)
        self.assertFalse(launch['credential_refs'])
        self.assertIs(session.routes.effective_config('explore', main), helper)
        self.assertIs(loki.current_config(), main)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.routes = routes()
        self.main = self.routes.effective_config('main')
        self.session = sessions.Session(runtime_config=self.main, routes=self.routes)
        self.enterContext(mock.patch.object(loki, '_DEFAULT_SESSION', self.session))

    def test_lazy_shared_target_and_independent_conversations(self):
        self.assertNotIn('auxiliary', self.routes.choices)
        helper = self.routes.effective_config('explore', self.main)
        self.assertEqual(helper.model, 'two')
        self.assertIs(self.routes.effective_config('webfetch', self.main), helper)
        changed = self.routes.fallback('webfetch', self.main)
        self.assertIs(changed.effective_config('explore', self.main), self.main)
        self.assertIs(changed.effective_config('webfetch', helper), helper)
        self.assertIs(self.routes.effective_config('explore', self.main), helper)
        self.assertEqual(routes().effective_config('main').model, 'one')

    def test_temporary_launch_keeps_saved_pin_after_lazy_selection(self):
        self.routes.select('main', 'next', self.main)
        saved = self.routes.snapshot()
        changed = routes()
        changed.override_for_launch({'model_selections': saved})
        self.assertIs(changed.effective_config('compaction', self.main), self.main)
        self.assertNotIn('main', changed.choices)
        self.assertEqual(changed.snapshot()['choices']['main'], 'next')
        self.assertEqual(changed.snapshot()['pins'], ['main'])
        changed.select('main', None, self.main)
        self.assertEqual(changed.snapshot()['choices']['main'], 'first')
        self.assertFalse(changed.snapshot()['pins'])

    def test_alias_does_not_repeat_an_exhausted_connection(self):
        selected = routes()
        selected.source.named_connections['alias'] = selected.source.named_connections['first']
        selected.source.selections['main'].candidates.append('alias')
        changed = selected.fallback('main', selected.effective_config('main'))
        self.assertIsNone(changed.fallback('main', changed.effective_config('main')))

    def test_fallback_skips_a_repeat_at_the_start_of_another_policy(self):
        selected = routes(POLICY.partition('[selection.main]')[0] + '''[selection.main]
        candidate.0 = first
        fallback = auxiliary
        [selection.auxiliary]
        candidate.0 = locked
        candidate.1 = first
        candidate.2 = next
        ''')
        main = selected.effective_config('main')
        changed = selected.fallback('main', main)
        self.assertEqual(changed.effective_config('main').model, 'two')
        self.assertIsNone(changed.fallback('main', changed.effective_config('main')))
        self.assertEqual(selected.choices, {'main': 'first'})
        resumed = selections.Routes(selected.source)
        resumed.restore({'model_selections': changed.snapshot()})
        self.assertEqual(resumed.owner('main'), 'auxiliary')
        self.assertIs(resumed.effective_config('main'), resumed.effective_config('auxiliary'))

        selected.select('auxiliary', 'first', main)
        self.assertIsNone(selected.fallback('main', main))

    def test_helper_skips_aliases_across_policies_but_cannot_advance_main(self):
        selected = routes()
        selected.source.named_connections['alias'] = selected.source.named_connections['first']
        policies = selected.source.selections
        policies['webfetch'] = settings.SelectionPolicy(['first'], fallback='explore')
        policies['explore'] = settings.SelectionPolicy(['alias'], fallback='auxiliary')
        policies['auxiliary'] = settings.SelectionPolicy(['first', 'next'])
        main = selected.effective_config('main')
        selected.effective_config('webfetch', main)
        changed = selected.fallback('webfetch', main)
        self.assertEqual(changed.effective_config('webfetch', main).model, 'two')
        self.assertIs(changed.effective_config('main'), main)

        policies['main'] = settings.SelectionPolicy(fallback='auxiliary')
        shared = selections.Routes(selected.source)
        main = shared.effective_config('main')
        shared.effective_config('webfetch', main)
        self.assertIsNone(shared.fallback('webfetch', main))
        self.assertIs(shared.effective_config('main'), main)

    def test_resume_main_after_adding_helper_checks_saved_destination(self):
        original = routes(POLICY.split('[selection.auxiliary]')[0])
        descriptor = connections.connection_descriptor_from_config(original.effective_config('main'))
        state = {'connection': descriptor.to_dict(), 'model_selections': original.snapshot()}
        resumed = routes()
        resumed.restore(state)
        self.assertEqual(resumed.restored_main(descriptor), self.main)
        with self.assertRaises(ValueError):
            routes(POLICY.replace('one.example', 'different.example')).restore(state)

        resumed.effective_config('auxiliary', self.main)
        state['model_selections'] = resumed.snapshot()
        with self.assertRaises(ValueError):
            routes(POLICY.replace('two.example', 'different.example')).restore(state)

    def test_fallback_resume_and_tampering(self):
        changed = self.routes.fallback('main', self.main)
        target = changed.effective_config('main')
        self.assertEqual(target.model, 'two')
        snapshot = {'model_selections': changed.snapshot()}
        resumed = routes()
        resumed.restore(snapshot)
        descriptor = connections.connection_descriptor_from_config(target)
        self.assertEqual(resumed.restored_main(descriptor), target)
        self.assertIsNone(resumed.fallback('main', target))
        with self.assertRaises(ValueError):
            resumed.restored_main(connections.connection_descriptor_from_config(self.main))
        with self.assertRaises(ValueError):
            routes(POLICY.replace('two.example', 'different.example')).restore(snapshot)
        snapshot['model_selections']['choices']['webfetch'] = 'first'
        with self.assertRaises(ValueError):
            routes().restore(snapshot)

    def test_acp_pin_and_reset_need_no_approval_for_derived_destinations(self):
        worker = acp_worker.Worker(self.session, mock.Mock())
        worker._set_choices([worker._disconnected_choice()], 'loki-disconnected')
        params = {'configId': 'model', 'value': 'loki-pin:next'}
        self.assertEqual(worker.describe_config_selection(params), {})
        options = worker.set_config_option(params)['configOptions']
        self.assertEqual(options[0]['currentValue'], params['value'])
        self.assertEqual(self.session.model, 'two')
        self.assertIsNone(self.session.routes.fallback('main', self.session.runtime_config))
        worker.set_config_option({'configId': 'model', 'value': 'loki-policy'})
        self.assertEqual(self.session.model, 'one')

    def test_save_failure_does_not_install_selection(self):
        self.session.chat_log_path = 'unpublished'
        with mock.patch.object(loki, 'save_chat_log', side_effect=OSError('conflict')), self.assertRaises(OSError):
            loki.select_connection('main', 'next')
        self.assertIs(self.session.runtime_config, self.main)
        self.assertIs(self.session.routes, self.routes)

    def test_export_round_trip_omits_derived_discovery(self):
        exported = selections.export_connection(self.main)
        self.assertNotIn('models_url', exported)
        self.assertEqual(routes(exported).config('exported'), self.main)
