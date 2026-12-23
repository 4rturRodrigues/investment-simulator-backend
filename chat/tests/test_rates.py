from datetime import date
from unittest.mock import Mock, patch

import httpx
from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, TestCase
from rest_framework.test import APITestCase

from chat.rates import daily_quotes, treasury_quotes
from .test_chat import call, final


class TreasuryTests(SimpleTestCase):
    def test_uses_the_nearest_maturity_from_the_latest_quote_date(self):
        csv = (
            'Tipo Titulo;Data Vencimento;Data Base;Taxa Compra Manha\n'
            'Tesouro Prefixado;01/01/2030;20/12/2026;12,30\n'
            'Tesouro Prefixado;01/01/2030;21/12/2026;12,20\n'
            'Tesouro Prefixado;01/01/2029;21/12/2026;12,10\n'
            'Tesouro IPCA+;15/08/2032;21/12/2026;7,05\n'
        )
        transport = httpx.MockTransport(lambda request: httpx.Response(200, text=csv))
        with httpx.Client(transport=transport) as client:
            quotes = treasury_quotes(client, date(2026, 12, 22))
        self.assertEqual(quotes['Tesouro Prefixado']['rate'], '12.10')
        self.assertEqual(quotes['Tesouro Prefixado']['maturity'], '2029-01-01')
        self.assertEqual(quotes['Tesouro IPCA+']['rate'], '7.05')


class DailyQuotesTests(TestCase):
    @patch('chat.rates.fetch_quotes')
    @patch('chat.rates.timezone.localdate')
    def test_fetches_once_per_day_and_preserves_quotes_on_failure(self, localdate, fetch):
        quotes = {'CDI': {'rate': '13.65', 'observed': '2026-12-21', 'maturity': None}}
        fetch.side_effect = [quotes, {}]
        for day, expected_calls in ((22, 1), (23, 2)):
            localdate.return_value = date(2026, 12, day)
            self.assertEqual(daily_quotes(), quotes)
            self.assertEqual(daily_quotes(), quotes)
            self.assertEqual(fetch.call_count, expected_calls)


class RateReferenceChatTests(APITestCase):
    @patch('chat.rates.daily_quotes', return_value={
        'CDI': {'rate': '13.65', 'observed': '2026-12-21', 'maturity': None},
        'Tesouro IPCA+': {'rate': '7.05', 'observed': '2026-12-21', 'maturity': '2032-08-15'},
    })
    @patch('chat.services.get_ai_provider')
    def test_monthly_income_uses_the_available_reference(self, get_provider, quotes):
        self.client.force_authenticate(get_user_model().objects.create_user(username='rate-user'))
        provider = Mock()
        get_provider.return_value = provider
        provider.respond.side_effect = [
            call({'monthly_income': 1000, 'annual_rate': None}, 'capitalForMonthlyIncome'),
            final('Simulação concluída.'),
        ]
        response = self.client.post('/api/chat/', {
            'prompt': 'Quanto eu preciso para ganhar R$ 1.000,00 por mês com investimentos?',
        })
        self.assertEqual(response.status_code, 200)
        result, = response.data['tool_results']
        self.assertEqual(result['arguments']['annual_rate'], 13.65)
        self.assertEqual(result['presentation']['comparison_label'], 'CDI')
        self.assertIn('CDI (13,65% ao ano)', response.data['answer'])
        self.assertIn('R$ 1.000,00 brutos por mês', response.data['answer'])
        self.assertIn('Sem impostos, inflação ou taxas', response.data['answer'])
        self.assertNotIn('IPCA', response.data['answer'])
        quotes.assert_called_once()
