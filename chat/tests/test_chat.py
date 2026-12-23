import asyncio
import json
from unittest.mock import Mock, patch
import httpx
from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, override_settings
from rest_framework.test import APITestCase, APITransactionTestCase
from chat.models import Conversation, Message
from chat.services import AIError, OpenAIProvider, run_chat, stream_chat
from chat.tools import execute_tool
from chat.views import stream_turn


def final(text='Resultado explicado.'):
    return {'output': [{'type': 'message', 'content': [{'type': 'output_text', 'text': text}]}]}


def call(arguments=None, name='simulate_investment'):
    return {'output': [{'type': 'function_call', 'call_id': 'call_1', 'name': name,
                        'arguments': json.dumps(arguments or {
                            'initial_amount': 1000, 'monthly_contribution': 100,
                            'annual_rate': 0, 'months': 12})}]}


class ToolTests(SimpleTestCase):
    def test_zero_rate(self):
        result = execute_tool('simulate_investment', call()['output'][0]['arguments'])
        self.assertEqual(result['result']['final_amount'], '2200.00')
        self.assertEqual(result['result']['earnings'], '0.00')

    def test_effective_annual_rate(self):
        result = execute_tool('simulate_investment', json.dumps({
            'initial_amount': 1000, 'monthly_contribution': 0, 'annual_rate': 12, 'months': 12}))
        self.assertEqual(result['result']['final_amount'], '1120.00')

    def test_simulate_investment_compounds_end_of_month_contributions(self):
        result = execute_tool('simulate_investment', json.dumps({
            'initial_amount': 1000, 'monthly_contribution': 100, 'annual_rate': 12, 'months': 12,
        }))['result']
        self.assertEqual(result['final_amount'], '2384.65')
        self.assertEqual(result['total_invested'], '2200.00')
        self.assertEqual(result['earnings'], '184.65')

    def test_simulate_investment_with_a_negative_rate(self):
        result = execute_tool('simulate_investment', json.dumps({
            'initial_amount': 1000, 'monthly_contribution': 0, 'annual_rate': -10, 'months': 12,
        }))['result']
        self.assertEqual(result['total_invested'], '1000.00')
        self.assertEqual(result['final_amount'], '900.00')
        self.assertEqual(result['earnings'], '-100.00')

    def test_time_to_goal_for_the_chat_examples(self):
        cases = [
            (1000000, 0, 100, 1, None, 553, '1000971.77'),
            (500000, 0, 700, 3, None, 366, '502235.94'),
            (1500000, 0, 800, 1, 12, 311, '1505869.35'),
            (750000, 12000, 500, 1, None, 301, '753133.04'),
        ]
        for goal, initial, amount, interval, rate, months, balance in cases:
            with self.subTest(goal=goal, interval=interval):
                response = execute_tool('timeToGoal', json.dumps({
                    'goal_amount': goal, 'initial_amount': initial, 'contribution_amount': amount,
                    'contribution_interval_months': interval, 'annual_rate': rate,
                }))
                self.assertEqual(response['status'], 'success')
                self.assertTrue(response['result']['reached'])
                self.assertEqual(response['result']['months'], months)
                self.assertEqual(response['result']['final_amount'], balance)

    def test_time_to_goal_with_quarterly_contributions(self):
        result = execute_tool('timeToGoal', json.dumps({
            'goal_amount': 1300, 'initial_amount': 0, 'contribution_amount': 700,
            'contribution_interval_months': 3, 'annual_rate': 0,
        }))['result']
        self.assertEqual(result['months'], 6)
        self.assertEqual(result['final_amount'], '1400.00')
        self.assertNotIn('defaults_used', result)

    def test_time_to_goal_before_the_next_contribution(self):
        result = execute_tool('timeToGoal', json.dumps({
            'goal_amount': 1120, 'initial_amount': 1000, 'contribution_amount': 100,
            'contribution_interval_months': 24, 'annual_rate': 12,
        }))['result']
        self.assertEqual(result['months'], 12)

    def test_time_to_goal_outside_projection(self):
        result = execute_tool('timeToGoal', json.dumps({
            'goal_amount': 2000, 'initial_amount': 1000, 'contribution_amount': 0,
            'contribution_interval_months': 1, 'annual_rate': 0,
        }))['result']
        self.assertFalse(result['reached'])
        self.assertIsNone(result['months'])
        self.assertEqual(result['searched_months'], 600)

    def test_time_to_goal_includes_both_endpoints_of_the_projection(self):
        for initial_amount, expected_month in [(600, 0), (0, 600)]:
            with self.subTest(initial_amount=initial_amount):
                result = execute_tool('timeToGoal', json.dumps({
                    'goal_amount': 600, 'initial_amount': initial_amount, 'contribution_amount': 1,
                    'contribution_interval_months': 1, 'annual_rate': 0,
                }))['result']
                self.assertTrue(result['reached'])
                self.assertEqual(result['months'], expected_month)
                self.assertEqual(result['final_amount'], '600.00')

    def test_contribution_to_goal_for_the_chat_examples(self):
        cases = [
            (1000000, 0, 120, None, '5003.41'),
            (1200000, 0, 96, None, '8367.50'),
            (1500000, 0, 144, 15, '4039.40'),
            (1000000, 30000, 120, None, '4614.08'),
        ]
        for goal, initial, months, rate, contribution in cases:
            with self.subTest(goal=goal, initial=initial):
                response = execute_tool('contributionToGoal', json.dumps({
                    'goal_amount': goal, 'initial_amount': initial,
                    'annual_rate': rate, 'months': months,
                }))
                self.assertEqual(response['status'], 'success')
                self.assertEqual(response['result']['monthly_contribution'], contribution)
                self.assertEqual(response['result']['months'], months)

    def test_contribution_to_goal_rounds_up_to_a_whole_cent(self):
        result = execute_tool('contributionToGoal', json.dumps({
            'goal_amount': 100, 'initial_amount': 0, 'annual_rate': 0, 'months': 3,
        }))['result']
        self.assertEqual(result['monthly_contribution'], '33.34')

    def test_contribution_to_goal_can_be_zero(self):
        result = execute_tool('contributionToGoal', json.dumps({
            'goal_amount': 1120, 'initial_amount': 1000, 'annual_rate': 12, 'months': 12,
        }))['result']
        self.assertEqual(result['monthly_contribution'], '0.00')

    def test_backend_reports_only_defaults_actually_used(self):
        cases = {
            'simulate_investment': {
                'initial_amount': 1000, 'monthly_contribution': 100, 'months': 12,
            },
            'timeToGoal': {
                'goal_amount': 1000000, 'initial_amount': 0, 'contribution_amount': 100,
                'contribution_interval_months': 1,
            },
            'contributionToGoal': {
                'goal_amount': 1000000, 'initial_amount': 30000, 'months': 120,
            },
        }
        for name, arguments in cases.items():
            for supplied_rate in (None, 0):
                with self.subTest(tool=name, supplied_rate=supplied_rate):
                    provider = Mock()
                    provider.respond.side_effect = [
                        call({**arguments, 'annual_rate': supplied_rate}, name=name), final(),
                    ]
                    result = run_chat([], 'Calcule a simulação.', provider)
                    tool_result = result['tool_results'][0]
                    self.assertEqual(tool_result['status'], 'success')
                    if supplied_rate is None:
                        self.assertEqual(tool_result['result']['defaults_used'], {'annual_rate': 10})
                        self.assertEqual(tool_result['arguments'], {**arguments, 'annual_rate': 10})
                        self.assertIn('rentabilidade anual efetiva de 10% ao ano', result['answer'])
                    else:
                        self.assertNotIn('defaults_used', tool_result['result'])
                        self.assertEqual(tool_result['arguments'], {**arguments, 'annual_rate': 0})
                        self.assertEqual(result['answer'], 'Resultado explicado.')

    def test_goal_tools_reject_invalid_or_missing_required_parameters(self):
        cases = [
            ('timeToGoal', {
                'goal_amount': 500000, 'initial_amount': 0, 'contribution_amount': 700,
                'contribution_interval_months': 3, 'annual_rate': None,
            }, [('contribution_interval_months', 0), ('contribution_interval_months', 1.5),
                ('contribution_amount', -1), ('initial_amount', None)]),
            ('contributionToGoal', {
                'goal_amount': 1000000, 'initial_amount': 30000, 'annual_rate': None, 'months': 120,
            }, [('months', None), ('months', 601), ('months', True)]),
        ]
        for name, arguments, invalid_fields in cases:
            for field in arguments:
                with self.subTest(tool=name, missing=field):
                    incomplete = arguments.copy()
                    del incomplete[field]
                    response = execute_tool(name, json.dumps(incomplete))
                    self.assertEqual(response['status'], 'error')
            for field, value in [*invalid_fields, ('goal_amount', 0), ('goal_amount', None)]:
                with self.subTest(tool=name, field=field, value=value):
                    response = execute_tool(name, json.dumps({**arguments, field: value}))
                    self.assertEqual(response['status'], 'error')

    def test_invalid_arguments_and_unknown_function(self):
        for raw in ['{}', '[]', 'null', '{', '{"months": NaN}']:
            self.assertEqual(execute_tool('simulate_investment', raw)['status'], 'error')
        self.assertEqual(execute_tool('__import__', '{}')['status'], 'error')
        for field, value in [('months', 601), ('months', True), ('annual_rate', -100), ('extra', 1)]:
            args = json.loads(call()['output'][0]['arguments'])
            args[field] = value
            self.assertEqual(execute_tool('simulate_investment', json.dumps(args))['status'], 'error')

    def test_tool_loop_passes_result_to_provider(self):
        provider = Mock()
        provider.respond.side_effect = [call(), final()]
        result = run_chat([], 'Simule', provider)
        self.assertEqual(result['tool_results'][0]['status'], 'success')
        messages = provider.respond.call_args.args[0]
        tool_output = next(m for m in messages if m.get('type') == 'function_call_output')
        self.assertEqual(json.loads(tool_output['output'])['result']['final_amount'], '2200.00')

    def test_clarification_needs_no_tools(self):
        provider = Mock()
        provider.respond.return_value = final('Qual a taxa anual?')
        self.assertEqual(run_chat([], 'Simule', provider)['tool_results'], [])

    def test_raw_result_is_replaced_with_formatted_calculation(self):
        provider = Mock()
        provider.respond.side_effect = [call(), final('Resultado: {"final_amount": "123.45"}')]
        result = run_chat([], 'Simule', provider)
        self.assertIn('Saldo final: R$ 2.200,00', result['answer'])
        self.assertNotIn('123.45', result['answer'])
        self.assertEqual(result['tool_results'][0]['result']['final_amount'], '2200.00')

    @override_settings(AI_MAX_ROUNDS=2)
    def test_loop_limit(self):
        provider = Mock()
        provider.respond.return_value = call()
        with self.assertRaises(AIError):
            run_chat([], 'Simule', provider)
        self.assertEqual(provider.respond.call_count, 2)

    @override_settings(AI_MAX_TOOL_CALLS=0)
    def test_call_limit(self):
        provider = Mock()
        provider.respond.return_value = call()
        with self.assertRaises(AIError):
            run_chat([], 'Simule', provider)

    @override_settings(OPENAI_API_KEY='')
    def test_missing_key(self):
        with self.assertRaises(AIError) as error:
            OpenAIProvider()
        self.assertEqual(error.exception.status_code, 503)

    @override_settings(OPENAI_API_KEY='test-key')
    @patch('chat.services.httpx.Client')
    def test_provider_timeout(self, client):
        client.return_value.__enter__.return_value.post.side_effect = httpx.ReadTimeout('timeout')
        with self.assertRaises(AIError) as error:
            OpenAIProvider().respond([])
        self.assertEqual(error.exception.status_code, 504)


class ChatAPITests(APITestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_user(username='alice')
        self.client.force_authenticate(self.user)

    def test_authentication_required(self):
        self.client.force_authenticate(None)
        self.assertEqual(self.client.post('/api/chat/', {'prompt': 'oi'}).status_code, 401)
        self.assertEqual(self.client.get('/api/health/').status_code, 200)

    def test_prompt_validation(self):
        for prompt in ['', '   ', 'x' * 8001]:
            self.assertEqual(self.client.post('/api/chat/', {'prompt': prompt}).status_code, 400)

    def test_tools_endpoint_lists_all_calculations(self):
        response = self.client.get('/api/tools/')
        self.assertEqual(response.status_code, 200)
        definitions = {tool['name']: tool for tool in response.data['tools']}
        self.assertEqual(set(definitions), {'simulate_investment', 'timeToGoal', 'contributionToGoal'})
        for name, definition in definitions.items():
            with self.subTest(tool=name):
                self.assertTrue(definition['strict'])
                parameters = definition['parameters']
                self.assertFalse(parameters['additionalProperties'])
                self.assertCountEqual(parameters['required'], parameters['properties'])
                self.assertIn({'type': 'null'}, parameters['properties']['annual_rate']['anyOf'])

    @patch('chat.views.run_chat')
    def test_persistence_and_history(self, run):
        run.return_value = {'answer': 'Olá', 'tool_results': []}
        response = self.client.post('/api/chat/', {'prompt': 'oi'})
        self.assertEqual(response.status_code, 200)
        conversation_id = response.data['conversation_id']
        self.client.post('/api/chat/', {'prompt': 'continue', 'conversation_id': conversation_id})
        self.assertEqual(len(run.call_args.args[0]), 2)
        self.assertEqual(Message.objects.count(), 4)
        self.assertEqual(len(self.client.get(f'/api/conversations/{conversation_id}/').data['messages']), 4)

    def test_other_users_cannot_access_conversation(self):
        other = get_user_model().objects.create_user(username='bob')
        conversation = Conversation.objects.create(user=other)
        self.assertEqual(self.client.get(f'/api/conversations/{conversation.id}/').status_code, 404)
        self.assertEqual(self.client.post('/api/chat/', {
            'prompt': 'oi', 'conversation_id': str(conversation.id)}).status_code, 404)

    @patch('chat.views.run_chat')
    def test_saved_json_is_formatted_in_history_and_follow_up(self, run):
        previous = run_chat([], 'Simule', Mock(respond=Mock(side_effect=[call(), final()])))
        run.return_value = {**previous, 'answer': '[{"final_amount": "2200.00"}]'}
        response = self.client.post('/api/chat/', {'prompt': 'Simule'})
        conversation_id = response.data['conversation_id']
        saved = self.client.get(f'/api/conversations/{conversation_id}/').data['messages'][-1]
        self.assertIn('Saldo final: R$ 2.200,00', saved['content'])
        self.assertNotIn('final_amount', saved['content'])
        self.client.post('/api/chat/', {'prompt': 'E antes?', 'conversation_id': conversation_id})
        self.assertEqual(run.call_args.args[0][-1]['content'], saved['content'])

    @patch('chat.views.run_chat', side_effect=AIError('Indisponível', 503))
    def test_provider_failure_does_not_persist(self, run):
        self.assertEqual(self.client.post('/api/chat/', {'prompt': 'oi'}).status_code, 503)
        self.assertEqual(Conversation.objects.count(), 0)
        self.assertEqual(Message.objects.count(), 0)


class StreamPacingTests(SimpleTestCase):
    def test_json_split_across_deltas_never_reaches_chat(self):
        chunks = ['Resultado anterior: ', '`', '``json\n[', '{"final_amount": "2200.00"}]', '\n```']

        async def provider_stream(messages, client):
            for chunk in chunks:
                yield 'delta', chunk
            yield 'completed', final(''.join(chunks))['output']

        async def read_events():
            provider = Mock(stream=provider_stream)
            return [event async for event in stream_chat([], 'Qual foi o resultado?', provider)]

        events = asyncio.run(read_events())
        self.assertEqual(events[0], {'type': 'answer_delta', 'text': chunks[0]})
        self.assertEqual(events[1]['type'], 'answer_reset')
        self.assertEqual(events[1]['text'], events[-1]['answer'])
        self.assertNotIn('final_amount', json.dumps(events))

    def test_optional_delay_splits_text_without_changing_the_saved_answer(self):
        answer = 'Projeção pronta.\nConfira o gráfico.'

        async def provider_events(*args):
            yield {'type': 'answer_delta', 'text': answer}
            yield {'type': 'complete', 'answer': answer, 'tool_results': []}

        async def read_events():
            return [
                json.loads(event)
                async for event in stream_turn(1, None, 'Simule.', [], None, None)
            ]

        for delay, expected in (
            (0, [answer]),
            (1, ['Projeção ', 'pronta.\n', 'Confira ', 'o ', 'gráfico.']),
        ):
            with self.subTest(delay=delay), override_settings(CHAT_STREAM_TEST_DELAY_MS=delay):
                with patch('chat.views.stream_chat', provider_events), patch(
                    'chat.views.save_turn', return_value=('conversation', 1),
                ) as save:
                    events = asyncio.run(read_events())
                self.assertEqual(events[0]['type'], 'heartbeat')
                self.assertEqual(events[-1]['type'], 'done')
                self.assertEqual([event['text'] for event in events[1:-1]], expected)
                self.assertEqual(save.call_args.args[3]['answer'], answer)


@override_settings(OPENAI_API_KEY='test-key', ALLOWED_HOSTS=['localhost'], CHAT_STREAM_TEST_DELAY_MS=0)
class StreamingChatTests(APITransactionTestCase):
    def setUp(self):
        from rest_framework.authtoken.models import Token

        user = get_user_model().objects.create_user(username='stream-user')
        self.token = Token.objects.create(user=user).key
        self.payload = {'prompt': 'Simule um cenário.',
                        'client_turn_id': '75249a23-c0cc-4872-b6f3-879079097121'}

    async def post_turn(self):
        from asgiref.testing import ApplicationCommunicator
        from django.core.asgi import get_asgi_application

        payload = json.dumps(self.payload).encode()
        client = ApplicationCommunicator(get_asgi_application(), {
            'type': 'http', 'method': 'POST', 'path': '/api/chat/', 'query_string': b'',
            'headers': [(b'host', b'localhost'), (b'content-type', b'application/json'),
                        (b'content-length', str(len(payload)).encode()),
                        (b'accept', b'application/x-ndjson'),
                        (b'authorization', f'Token {self.token}'.encode())],
        })
        await client.send_input({'type': 'http.request', 'body': payload})
        return client, await client.receive_output(timeout=3)

    async def read_events(self, client):
        events = []
        while (body := await client.receive_output(timeout=3)).get('more_body'):
            events.append(json.loads(body['body']))
        await client.wait(timeout=3)
        return events

    def test_emits_validated_result_early_and_replays_committed_turn(self):
        async def provider_stream(provider, messages, client):
            if messages[-1].get('role') == 'user':
                yield 'delta', 'Vou calcular.'
                yield 'completed', call()['output']
            else:
                await finish.wait()
                yield 'delta', 'Cenário '
                yield 'delta', 'calculado.'
                yield 'completed', final('Cenário calculado.')['output']

        async def check():
            with patch.object(OpenAIProvider, 'stream', provider_stream):
                client, response = await self.post_turn()
                self.assertEqual(response['status'], 200)
                self.assertIn(b'application/x-ndjson', dict(response['headers'])[b'Content-Type'])
                for kind in ('heartbeat', 'answer_delta', 'answer_reset', 'tool_result'):
                    event = json.loads((await client.receive_output(timeout=3))['body'])
                    self.assertEqual(event['type'], kind)
                self.assertEqual(event['tool_result']['result']['balances'][-1], '2200.00')
                finish.set()
                received = await self.read_events(client)
            self.assertEqual([event['type'] for event in received],
                             ['answer_delta', 'answer_delta', 'done'])
            with patch.object(OpenAIProvider, 'stream', side_effect=AssertionError('duplicate run')):
                client, response = await self.post_turn()
                self.assertEqual(response['status'], 200)
                replayed = await self.read_events(client)
            self.assertEqual(replayed[-1], received[-1])
            return received[-1]

        finish = asyncio.Event()
        done = asyncio.run(check())
        assistant = Message.objects.get(id=done['turn_id'])
        self.assertEqual(assistant.content, 'Cenário calculado.')
        self.assertEqual(str(assistant.conversation_id), done['conversation_id'])
        self.assertEqual(Message.objects.count(), 2)

    def test_closing_stream_releases_turn_for_retry(self):
        from chat.models import ChatRequest

        async def provider_stream(provider, messages, client):
            try:
                yield 'delta', 'Parcial'
                await asyncio.Event().wait()
            finally:
                stopped.set()

        async def check():
            with patch.object(OpenAIProvider, 'stream', provider_stream):
                client, response = await self.post_turn()
                self.assertEqual(response['status'], 200)
                await client.receive_output(timeout=3)
                self.assertEqual(json.loads((await client.receive_output(timeout=3))['body'])['text'],
                                 'Parcial')
                duplicate, response = await self.post_turn()
                self.assertEqual(response['status'], 409)
                await duplicate.wait(timeout=3)
                await client.send_input({'type': 'http.disconnect'})
                await client.wait(timeout=3)
                self.assertTrue(stopped.is_set())

        stopped = asyncio.Event()
        asyncio.run(check())
        self.assertFalse(ChatRequest.objects.exists())
        self.assertFalse(Message.objects.exists())


class BrowserChatTests(APITestCase):
    @patch('chat.views.run_chat', return_value={'answer': 'Resposta da IA.', 'tool_results': []})
    def test_guest_can_send_without_token_and_history_is_session_scoped(self, run):
        from rest_framework.test import APIClient

        browser = APIClient(enforce_csrf_checks=True)
        self.assertEqual(browser.get('/api/conversations/').status_code, 401)
        session = browser.get('/api/chat/session/')
        self.assertFalse(session.data['authenticated'])
        self.assertFalse(get_user_model().objects.exists())
        self.assertEqual(browser.post('/api/chat/session/').status_code, 403)
        session = browser.post('/api/chat/session/', HTTP_X_CSRFTOKEN=session.data['csrf_token'])
        self.assertEqual(session.status_code, 200)
        self.assertTrue(session.data['authenticated'])
        self.assertFalse(get_user_model().objects.get().has_usable_password())

        self.assertEqual(browser.post('/api/chat/', {'prompt': 'Olá'}).status_code, 403)
        turn = browser.post('/api/chat/', {'prompt': 'Olá'},
                            HTTP_X_CSRFTOKEN=session.data['csrf_token'])
        self.assertEqual(turn.status_code, 200)
        self.assertEqual(turn.data['answer'], 'Resposta da IA.')
        run.assert_called_once_with([], 'Olá')
        conversation_id = turn.data['conversation_id']
        self.assertEqual(browser.get('/api/conversations/').data[0]['conversation_id'], conversation_id)
        self.assertTrue(browser.get('/api/chat/session/').data['authenticated'])

        other = APIClient(enforce_csrf_checks=True)
        other_session = other.get('/api/chat/session/')
        other.post('/api/chat/session/', HTTP_X_CSRFTOKEN=other_session.data['csrf_token'])
        self.assertEqual(other.get('/api/conversations/').data, [])
        self.assertEqual(other.get(f'/api/conversations/{conversation_id}/').status_code, 404)
