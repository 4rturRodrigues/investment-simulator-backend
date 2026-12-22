import json
from unittest.mock import Mock, patch
import httpx
from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, override_settings
from rest_framework.test import APITestCase
from chat.models import Conversation, Message
from chat.services import AIError, OpenAIProvider, run_chat
from chat.tools import execute_tool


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

    @patch('chat.views.run_chat', side_effect=AIError('Indisponível', 503))
    def test_provider_failure_does_not_persist(self, run):
        self.assertEqual(self.client.post('/api/chat/', {'prompt': 'oi'}).status_code, 503)
        self.assertEqual(Conversation.objects.count(), 0)
        self.assertEqual(Message.objects.count(), 0)
