"""Registro explícito: somente funções cadastradas podem ser executadas pela IA."""
import json
import logging
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
from typing import Callable
from jsonschema import Draft202012Validator, ValidationError

logger = logging.getLogger(__name__)

INITIAL_AMOUNT = {'type': 'number', 'minimum': 0, 'maximum': 1e12}
CONTRIBUTION_AMOUNT = {'type': 'number', 'minimum': 0, 'maximum': 1e9}
ANNUAL_RATE = {'type': 'number', 'minimum': -99, 'maximum': 100}
MAX_MONTHS = 600
MONTHS = {'type': 'integer', 'minimum': 1, 'maximum': MAX_MONTHS}
GOAL_AMOUNT = {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 1e12}
CENT = Decimal('0.01')
ASSUMPTIONS = 'Taxa anual efetiva constante; aportes no fim do mês; sem impostos, inflação ou taxas.'

@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    properties: dict
    handler: Callable

    @property
    def parameters(self):
        return self.argument_schema()

    def argument_schema(self, use_context=False):
        properties = {}
        for name, schema in self.properties.items():
            if name == 'annual_rate' or (use_context and 'anyOf' not in schema):
                description = ('Envie null para reutilizar o valor salvo ou indicar que está ausente.'
                               if use_context else 'Taxa efetiva em % ao ano. Envie null para usar Selic e CDI.')
                schema = {'anyOf': [schema, {'type': 'null'}], 'description': description}
            properties[name] = schema
        return {'type': 'object', 'properties': properties, 'required': list(properties),
                'additionalProperties': False}

    def definition(self, use_context=False):
        return {'type': 'function', 'name': self.name, 'description': self.description,
                'parameters': self.argument_schema(use_context), 'strict': True}


def annual_growth_factor(annual_rate):
    return 1 + Decimal(str(annual_rate)) / 100


def money(value):
    return str(value.quantize(CENT))


def simulate_investment(*, initial_amount, monthly_contribution, annual_rate, months):
    """Taxa anual efetiva; aportes ao final do mês; sem impostos ou taxas."""
    with localcontext() as ctx:
        ctx.prec = 40
        balance = Decimal(str(initial_amount))
        contribution = Decimal(str(monthly_contribution))
        monthly_growth = annual_growth_factor(annual_rate) ** (Decimal(1) / 12)
        balances = [money(balance)]
        for _ in range(months):
            balance = balance * monthly_growth + contribution
            balances.append(money(balance))
        invested = Decimal(str(initial_amount)) + contribution * months
        return {'currency': 'BRL', 'final_amount': money(balance),
                'total_invested': money(invested), 'earnings': money(balance - invested),
                'balances': balances,
                'months': months, 'assumptions': ASSUMPTIONS}


def time_to_goal(*, goal_amount, initial_amount, contribution_amount, contribution_interval_months,
                 annual_rate):
    with localcontext() as ctx:
        ctx.prec = 40
        goal = Decimal(str(goal_amount))
        initial = Decimal(str(initial_amount))
        contribution = Decimal(str(contribution_amount))
        annual_growth = annual_growth_factor(annual_rate)
        interval = int(contribution_interval_months)
        # Para cada posição no ciclo, os aportes já acumulados têm as mesmas
        # idades da posição anterior mais um termo, relativo ao primeiro aporte.
        growth = []
        contribution_factors = [Decimal(0)] * interval
        result = {'currency': 'BRL', 'goal_amount': money(goal), 'assumptions': ASSUMPTIONS}
        balances = []
        for month in range(MAX_MONTHS + 1):
            growth.append(annual_growth ** (Decimal(month) / 12))
            position = month % interval
            if month >= interval:
                contribution_factors[position] += growth[month - interval]
            balance = initial * growth[month] + contribution * contribution_factors[position]
            balances.append(money(balance))
            if balance >= goal:
                return {**result, 'reached': True, 'months': month, 'final_amount': balances[-1],
                        'balances': balances}
        return {**result, 'reached': False, 'months': None, 'searched_months': MAX_MONTHS,
                'final_amount': balances[-1], 'balances': balances}


def contribution_to_goal(*, goal_amount, initial_amount, annual_rate, months):
    with localcontext() as ctx:
        ctx.prec = 40
        months = int(months)
        goal = Decimal(str(goal_amount))
        annual_growth = annual_growth_factor(annual_rate)
        initial_at_end = Decimal(str(initial_amount)) * annual_growth ** (Decimal(months) / 12)
        # Saldo final gerado por uma unidade de aporte a cada fim de mês.
        contribution_factor = sum(annual_growth ** (Decimal(age) / 12) for age in range(months))
        required = max(Decimal(0), (goal - initial_at_end) / contribution_factor)
        monthly_contribution = required.quantize(CENT, rounding=ROUND_CEILING)
        projection = simulate_investment(
            initial_amount=initial_amount, monthly_contribution=monthly_contribution,
            annual_rate=annual_rate, months=months,
        )
        return {'currency': 'BRL', 'goal_amount': money(goal), 'months': months,
                'monthly_contribution': str(monthly_contribution),
                'balances': projection['balances'],
                'assumptions': ASSUMPTIONS}


def capital_for_monthly_income(*, monthly_income, annual_rate):
    income = Decimal(str(monthly_income))
    result = {
        'currency': 'BRL', 'monthly_income': money(income), 'required_capital': None,
        'assumptions': (
            'Renda mensal bruta com taxa constante e retirada integral dos juros de cada mês. '
            'O principal nominal é preservado. Sem impostos, inflação ou taxas.'
        ),
    }
    if annual_rate <= 0:
        return result

    with localcontext() as ctx:
        rate = Decimal(str(annual_rate))
        ctx.prec = max(40, income.adjusted() - rate.adjusted() + 20)
        annual_return = rate / 100
        monthly_growth = annual_growth_factor(annual_rate) ** (Decimal(1) / 12)
        # Equivale a monthly_growth - 1, sem cancelar os dígitos de taxas pequenas.
        monthly_return = annual_return / sum(monthly_growth ** age for age in range(12))
        capital = income / monthly_return
        result['required_capital'] = str(capital.quantize(CENT, rounding=ROUND_CEILING))
    return result


TOOLS = {
    'simulate_investment': Tool(
        name='simulate_investment',
        description='Projeta o saldo final em BRL com juros compostos e aportes mensais.',
        properties={'initial_amount': INITIAL_AMOUNT, 'monthly_contribution': CONTRIBUTION_AMOUNT,
                    'annual_rate': ANNUAL_RATE, 'months': MONTHS,
                    'scenario_title': {
                        'anyOf': [{'type': 'string'}, {'type': 'null'}],
                        'description': 'Título curto em português que distingue o cenário com base '
                                       'no que o usuário comparou, como "Com aportes mensais". '
                                       'Use null sem um nome útil. O sistema acrescenta Selic ou CDI.',
                    }},
        handler=simulate_investment,
    ),
    'capitalForMonthlyIncome': Tool(
        name='capitalForMonthlyIncome',
        description='Calcula quanto investir para obter uma renda mensal bruta em BRL '
                    'retirando apenas os rendimentos, sem consumir o principal nominal.',
        properties={'monthly_income': GOAL_AMOUNT, 'annual_rate': ANNUAL_RATE},
        handler=capital_for_monthly_income,
    ),
    'timeToGoal': Tool(
        name='timeToGoal',
        description='Calcula o primeiro mês em que o saldo atinge uma meta em BRL. '
                    'Informe o valor por aporte e o intervalo em meses. Por exemplo, para '
                    'R$ 700 a cada três meses, use valor 700 e intervalo 3.',
        properties={'goal_amount': GOAL_AMOUNT, 'initial_amount': INITIAL_AMOUNT,
                    'contribution_amount': CONTRIBUTION_AMOUNT,
                    'contribution_interval_months': MONTHS, 'annual_rate': ANNUAL_RATE},
        handler=time_to_goal,
    ),
    'contributionToGoal': Tool(
        name='contributionToGoal',
        description='Calcula o aporte mensal necessário para atingir uma meta em BRL '
                    'ao fim do prazo. Converta o prazo informado em meses.',
        properties={'goal_amount': GOAL_AMOUNT, 'initial_amount': INITIAL_AMOUNT,
                    'annual_rate': ANNUAL_RATE, 'months': MONTHS},
        handler=contribution_to_goal,
    ),
}


def parse_arguments(name, raw_arguments):
    def reject_constant(value):
        raise ValueError('Número não finito.')

    arguments = json.loads(raw_arguments, parse_constant=reject_constant)
    if name == 'simulate_investment' and isinstance(arguments, dict):
        arguments.setdefault('scenario_title', None)
    return arguments


def execute_tool(name, raw_arguments):
    tool = TOOLS.get(name)
    if tool is None:
        return {'name': name, 'status': 'error', 'error': 'Ferramenta não permitida.'}
    try:
        arguments = parse_arguments(name, raw_arguments)
        Draft202012Validator(tool.parameters).validate(arguments)
    except (ValueError, TypeError, ValidationError):
        return {'name': name, 'status': 'error', 'error': 'Argumentos inválidos para a ferramenta.'}
    try:
        if arguments['annual_rate'] is not None:
            return calculate(tool, arguments)

        from .rates import BCB_SERIES, daily_quotes

        quotes = daily_quotes()
        scenarios = []
        for reference in BCB_SERIES:
            if reference in quotes:
                quote = quotes[reference]
                inputs = {**arguments, 'annual_rate': float(quote['rate'])}
                scenario = calculate(tool, inputs)
                scenario['result']['rate_reference'] = {
                    'name': reference, 'observed': quote['observed'],
                    'source': 'Banco Central do Brasil',
                }
                scenarios.append(scenario)
        if scenarios:
            return {'name': name, 'status': 'success', 'scenarios': scenarios}
        return {'name': name, 'status': 'error', 'code': 'rates_unavailable',
                'error': 'Selic e CDI indisponíveis. Informe uma rentabilidade para simular.'}
    except Exception:
        logger.exception('Falha na ferramenta %s', name)
        return {'name': name, 'status': 'error', 'error': 'Não foi possível executar a função.'}


def calculate(tool, arguments):
    arguments = arguments.copy()
    title = arguments.pop('scenario_title', None)
    result = tool.handler(**arguments)
    if title and (title := ' '.join(title.split())[:80].strip()):
        result['scenario_title'] = title
    json.dumps(result, allow_nan=False)
    return {'name': tool.name, 'status': 'success', 'arguments': arguments, 'result': result}
