import asyncio
import json
from unittest.mock import Mock, patch
import httpx
from django.contrib.auth import get_user_model
from django.core.cache import cache
from django.test import SimpleTestCase, override_settings
from rest_framework.test import APITestCase, APITransactionTestCase
from chat.models import Conversation, Message, SimulationContext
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
            (1000000, 0, 100, 1, 10, 553, '1000971.77'),
            (500000, 0, 700, 3, 10, 366, '502235.94'),
            (1500000, 0, 800, 1, 12, 311, '1505869.35'),
            (750000, 12000, 500, 1, 10, 301, '753133.04'),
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
        self.assertEqual(result['balances'], ['0.00'] * 3 + ['700.00'] * 3 + ['1400.00'])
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
        self.assertEqual(result['balances'], ['1000.00'] * 601)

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
            (1000000, 0, 120, 10, '5003.41'),
            (1200000, 0, 96, 10, '8367.50'),
            (1500000, 0, 144, 15, '4039.40'),
            (1000000, 30000, 120, 10, '4614.08'),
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
        self.assertEqual(result['balances'], ['0.00', '33.34', '66.68', '100.02'])

    def test_contribution_to_goal_can_be_zero(self):
        result = execute_tool('contributionToGoal', json.dumps({
            'goal_amount': 1120, 'initial_amount': 1000, 'annual_rate': 12, 'months': 12,
        }))['result']
        self.assertEqual(result['monthly_contribution'], '0.00')

    @patch('chat.rates.daily_quotes', return_value={
        'Selic': {'rate': '13.75', 'observed': '2026-12-21'},
        'CDI': {'rate': '13.65', 'observed': '2026-12-18'},
    })
    def test_backend_uses_market_rates_only_when_the_user_omits_the_rate(self, quotes):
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
                    labels = {'scenario_title': '  Com aportes mensais  '} if name == 'simulate_investment' else {}
                    provider.respond.side_effect = [
                        call({**arguments, **labels, 'annual_rate': supplied_rate}, name=name), final(),
                    ]
                    result = run_chat([], 'Calcule a simulação.', provider)
                    tool_result = result['tool_results'][0]
                    self.assertEqual(tool_result['status'], 'success')
                    if labels:
                        self.assertTrue(all(
                            item['result']['scenario_title'] == 'Com aportes mensais'
                            for item in result['tool_results']
                        ))
                    if supplied_rate is None:
                        scenarios = result['tool_results']
                        self.assertEqual([item['arguments']['annual_rate'] for item in scenarios],
                                         [13.75, 13.65])
                        self.assertEqual([item['result']['rate_reference']['name'] for item in scenarios],
                                         ['Selic', 'CDI'])
                        self.assertNotIn('annual_rate', result['simulation_context'])
                        self.assertIn('Banco Central do Brasil', result['answer'])
                        self.assertIn('Selic de 13,75% ao ano, observada em 21/12/2026', result['answer'])
                        self.assertIn('CDI de 13,65% ao ano, observada em 18/12/2026', result['answer'])
                        self.assertIn('escolher outra rentabilidade', result['answer'])
                    else:
                        self.assertNotIn('defaults_used', tool_result['result'])
                        self.assertEqual(tool_result['arguments'], {**arguments, 'annual_rate': 0})
                        self.assertEqual(result['answer'], 'Resultado explicado.')

        self.assertEqual(quotes.call_count, len(cases))

    def test_monthly_income_capital_uses_effective_monthly_interest_and_rounds_up(self):
        result = execute_tool('capitalForMonthlyIncome', json.dumps({
            'monthly_income': 1000, 'annual_rate': 12,
        }))['result']
        self.assertEqual(result['required_capital'], '105387.49')

    @patch('chat.rates.daily_quotes', return_value={})
    def test_unavailable_market_rates_requests_a_rate(self, quotes):
        provider = Mock()
        provider.respond.side_effect = [
            call({'monthly_income': 1000, 'annual_rate': None}, 'capitalForMonthlyIncome'),
            final(),
        ]
        result = run_chat([], 'Quanto preciso para ganhar mil reais ao mês?', provider)
        self.assertEqual(result['tool_results'][0]['code'], 'rates_unavailable')
        self.assertIn('indisponíveis', result['answer'])
        self.assertIn('informar uma rentabilidade anual', result['answer'])

    def test_monthly_income_is_not_possible_at_nonpositive_rates(self):
        for rate in (0, -5):
            with self.subTest(rate=rate):
                result = execute_tool('capitalForMonthlyIncome', json.dumps({
                    'monthly_income': 1000, 'annual_rate': rate,
                }))['result']
                self.assertIsNone(result['required_capital'])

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

    def test_clarification_uses_the_user_messages_without_legacy_client_defaults(self):
        provider = Mock()
        provider.respond.return_value = final('Qual o investimento inicial e o aporte mensal?')
        legacy_defaults = (
            '\n\nResponda em português do Brasil. Para simulações solicitadas, se algum parâmetro '
            'estiver ausente neste pedido e no contexto anterior, use os valores padrão que escolhi: '
            'R$ 1000 de investimento inicial, R$ 100 de aporte mensal, '
            '120 meses e taxa efetiva anual de 12%.'
        )
        previous = 'Quero simular um investimento.'
        prompt = 'Simule por 4 anos.'
        result = run_chat(
            [{'role': 'user', 'content': previous + legacy_defaults}],
            prompt + legacy_defaults,
            provider,
        )
        self.assertEqual(provider.respond.call_args.args[0][:2], [
            {'role': 'user', 'content': previous}, {'role': 'user', 'content': prompt},
        ])
        self.assertEqual(result['answer'], 'Qual o investimento inicial e o aporte mensal?')
        self.assertEqual(result['tool_results'], [])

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
        self.assertEqual(set(definitions), {'simulate_investment', 'timeToGoal', 'contributionToGoal',
                                            'capitalForMonthlyIncome'})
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

    @patch('chat.rates.daily_quotes')
    @patch('chat.services.get_ai_provider')
    def test_follow_up_uses_latest_saved_field_and_falls_back_per_field(self, get_provider, quotes):
        inputs = {'initial_amount': 1000, 'monthly_contribution': 100, 'annual_rate': 8, 'months': 12}
        get_provider.return_value.respond.side_effect = [
            call(inputs), final(),
            call({'annual_rate': 0}, name='remember_simulation_inputs'), final('Taxa atualizada.'),
            call({'months': 24}), final(),
        ]
        first = self.client.post('/api/chat/', {
            'prompt': 'Simule R$ 1.000, R$ 100 mensais, 8% ao ano e 12 meses.',
        })
        self.assertEqual(first.status_code, 200)
        conversation_id = first.data['conversation_id']
        updated = self.client.post('/api/chat/', {
            'conversation_id': conversation_id, 'prompt': 'A taxa correta é 0% ao ano.',
        })
        self.assertEqual(updated.status_code, 200)
        self.assertEqual(updated.data['tool_results'], [])
        conversation = Conversation.objects.get(pk=conversation_id)
        for _ in range(20):
            Message.objects.create(conversation=conversation, role='user', content='Outra pergunta')
        response = self.client.post('/api/chat/', {
            'conversation_id': conversation_id, 'prompt': 'E se eu investir por 24 meses?',
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data['tool_results'][0]['arguments'], {**inputs, 'annual_rate': 0, 'months': 24})
        self.assertEqual(response.data['tool_results'][0]['result']['final_amount'], '3400.00')
        latest = conversation.simulation_context.latest('message_id')
        self.assertEqual(latest.months, 24)
        self.assertEqual(latest.annual_rate, 0)
        self.assertEqual(latest.initial_amount, 1000)
        self.assertEqual(latest.contribution_amount, 100)
        quotes.assert_not_called()

    @patch('chat.services.get_ai_provider')
    def test_alternatives_create_snapshots_and_clarifications_fill_pending_rows(self, get_provider):
        self.addCleanup(cache.clear)
        get_provider.return_value.respond.side_effect = [
            call({'initial_amount': 100000, 'months': 60, 'annual_rate': 12}), final(),
            call({'monthly_contribution': 2000, 'new_scenario': True}), final(),
            call({'annual_rate': 15, 'annual_rate_source': 'user_request'}), final(),
            call({'annual_rate': 15, 'annual_rate_source': 'user_request'}), final(),
            final('Olá.'),
        ]
        conversation_id = None
        for prompt in (
            'Quero investir 100 mil durante 5 anos com 12% ao ano.',
            'E se eu tiver um aporte mensal de 2 mil?',
            'Me mostre agora com rentabilidade de 15% ao ano.',
            'Refaça com 15%.',
            'Obrigado.',
        ):
            data = {'prompt': prompt}
            if conversation_id:
                data['conversation_id'] = conversation_id
            response = self.client.post('/api/chat/', data)
            self.assertEqual(response.status_code, 200)
            conversation_id = response.data['conversation_id']

        rows = SimulationContext.objects.filter(conversation_id=conversation_id).order_by('message_id')
        self.assertEqual(list(rows.values_list(
            'initial_amount', 'months', 'annual_rate', 'contribution_amount', 'contribution_interval_months',
        )), [
            (100000, 60, 12, None, None),
            (100000, 60, 12, 2000, 1),
            (100000, 60, 15, 2000, 1),
        ])
        get_provider.return_value.respond.side_effect = [
            call({'initial_amount': 1000, 'months': 12, 'annual_rate': 12}), final(),
            call({'monthly_contribution': 100, 'new_scenario': False}), final(),
        ]
        first = self.client.post('/api/chat/', {'prompt': 'Simule 1000 por 12 meses a 12%.'})
        response = self.client.post('/api/chat/', {
            'prompt': 'O aporte mensal é 100.', 'conversation_id': first.data['conversation_id'],
        })
        self.assertEqual(response.status_code, 200)
        row = SimulationContext.objects.get(conversation_id=first.data['conversation_id'])
        self.assertEqual(row.contribution_amount, 100)
        self.assertFalse(row.pending)

    @patch('chat.rates.daily_quotes')
    @patch('chat.services.get_ai_provider')
    def test_goal_uses_latest_rate_unless_user_selects_another(self, get_provider, quotes):
        self.addCleanup(cache.clear)
        conversation = Conversation.objects.create(user=self.user)
        for rate in (12, 15):
            message = Message.objects.create(conversation=conversation, role='user', content=f'Taxa de {rate}%.')
            SimulationContext.objects.create(
                conversation=conversation, message=message, initial_amount=100000,
                contribution_amount=2000, contribution_interval_months=1, annual_rate=rate, months=60,
            )
        goal = {'goal_amount': 1000000, 'months': 120, 'annual_rate': 12}
        get_provider.return_value.respond.side_effect = [
            call(goal, name='contributionToGoal'), final(),
            call({**goal, 'annual_rate_source': 'user_request'}, name='contributionToGoal'), final(),
        ]
        for prompt, expected_rate in (
            ('Quanto preciso investir mensalmente para atingir 1kk em dez anos?', 15),
            ('Agora use 12% ao ano para essa meta.', 12),
        ):
            result = self.client.post('/api/chat/', {
                'conversation_id': str(conversation.pk), 'prompt': prompt,
            })
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.data['tool_results'][0]['arguments'], {
                **goal, 'annual_rate': expected_rate, 'initial_amount': 100000,
            })
            self.assertEqual(conversation.simulation_context.latest('message_id').annual_rate, expected_rate)
        quotes.assert_not_called()

    @patch('chat.services.get_ai_provider')
    def test_recent_investments_defaults_to_five_complete_projections(self, get_provider):
        self.addCleanup(cache.clear)
        conversation = Conversation.objects.create(user=self.user)
        for rate in range(1, 8):
            message = Message.objects.create(conversation=conversation, role='user', content='Simule')
            SimulationContext.objects.create(
                conversation=conversation, message=message, initial_amount=1000, contribution_amount=100,
                contribution_interval_months=1, annual_rate=rate, months=12 if rate != 7 else None,
            )
        get_provider.return_value.respond.side_effect = [
            call({'count': None}, name='show_recent_investments'), final(),
            call({'count': 2}, name='show_recent_investments'), final(),
        ]
        for count, rates in (('', [6, 5, 4, 3, 2]), (' dois', [6, 5])):
            response = self.client.post('/api/chat/', {
                'prompt': f'Mostre gráficos separados dos últimos{count} investimentos.',
                'conversation_id': str(conversation.pk),
            })
            self.assertEqual(response.status_code, 200)
            self.assertEqual([item['arguments']['annual_rate'] for item in response.data['tool_results']], rates)
        self.assertEqual(conversation.simulation_context.count(), 7)

    @patch('chat.rates.daily_quotes')
    def test_missing_amounts_and_duration_are_requested_before_looking_up_rates(self, quotes):
        provider = Mock(respond=Mock(side_effect=[call({'annual_rate': None}), final()]))
        result = run_chat([], 'Quero simular um investimento.', provider)
        self.assertEqual(result['tool_results'], [])
        self.assertEqual(result['answer'],
                         'Para fazer o cálculo, informe investimento inicial, aporte mensal e tempo de investimento.')
        quotes.assert_not_called()

    def test_other_users_cannot_access_conversation(self):
        other = get_user_model().objects.create_user(username='bob')
        conversation = Conversation.objects.create(user=other)
        self.assertEqual(self.client.get(f'/api/conversations/{conversation.id}/').status_code, 404)
        self.assertEqual(self.client.post('/api/chat/', {
            'prompt': 'oi', 'conversation_id': str(conversation.id)}).status_code, 404)

    @patch('chat.views.run_chat')
    def test_chat_and_history_publish_labels_without_internal_reference_data(self, run):
        previous = run_chat([], 'Simule', Mock(respond=Mock(side_effect=[call(), final()])))
        values = previous['tool_results'][0]['result']
        values['scenario_title'] = 'Com aportes mensais'
        values['rate_reference'] = {'name': 'Selic', 'observed': '2026-12-21'}
        run.return_value = previous

        response = self.client.post('/api/chat/', {'prompt': 'Simule'})
        self.assertEqual(response.status_code, 200)
        conversation_id = response.data['conversation_id']
        history = self.client.get(f'/api/conversations/{conversation_id}/').data['messages'][-1]
        result = response.data['tool_results'][0]
        self.assertEqual(history['tool_results'][0], result)
        self.assertEqual(result['presentation'], {
            'label': 'Com aportes mensais · Selic',
            'comparison_label': 'Selic',
        })
        self.assertNotIn('rate_reference', result['result'])
        self.assertNotIn('scenario_title', result['result'])
        self.assertIn('rate_reference', Message.objects.get(role='assistant').tool_results[0]['result'])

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
    @override_settings(AI_MAX_TOOL_CALLS=1)
    @patch('chat.rates.daily_quotes', return_value={
        'Selic': {'rate': '13.75', 'observed': '2026-12-21'},
        'CDI': {'rate': '13.65', 'observed': '2026-12-21'},
    })
    def test_one_monthly_income_call_streams_both_market_scenarios(self, quotes):
        provider = Mock()

        async def provider_stream(messages, client):
            if messages[-1].get('role') == 'user':
                yield 'completed', call(
                    {'monthly_income': 1000, 'annual_rate': None}, 'capitalForMonthlyIncome',
                )['output']
            else:
                yield 'completed', final()['output']

        async def collect():
            return [event async for event in stream_chat([], 'Quanto investir?', provider)]

        provider.stream = provider_stream
        events = asyncio.run(collect())
        scenarios = [event['tool_result'] for event in events if event['type'] == 'tool_result']
        self.assertEqual([item['id'] for item in scenarios], ['1', '2'])
        self.assertEqual(events[-1]['tool_results'], scenarios)
        self.assertIn('Com Selic (13,75% ao ano)', events[-1]['answer'])
        self.assertIn('Com CDI (13,65% ao ano)', events[-1]['answer'])
        quotes.assert_called_once()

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

        async def provider_events(*args, **kwargs):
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


@override_settings(AI_PROVIDER='openai', OPENAI_API_KEY='test-key',
                   ALLOWED_HOSTS=['localhost'], CHAT_STREAM_TEST_DELAY_MS=0)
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
        run.assert_called_once_with([], 'Olá', saved_context={})
        conversation_id = turn.data['conversation_id']
        self.assertEqual(browser.get('/api/conversations/').data[0]['conversation_id'], conversation_id)
        self.assertTrue(browser.get('/api/chat/session/').data['authenticated'])

        other = APIClient(enforce_csrf_checks=True)
        other_session = other.get('/api/chat/session/')
        other.post('/api/chat/session/', HTTP_X_CSRFTOKEN=other_session.data['csrf_token'])
        self.assertEqual(other.get('/api/conversations/').data, [])
        self.assertEqual(other.get(f'/api/conversations/{conversation_id}/').status_code, 404)
