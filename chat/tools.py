"""Registro explícito: somente funções cadastradas podem ser executadas pela IA."""
import json
import logging
from dataclasses import dataclass, field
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

INVESTMENT_DEFAULTS = {'annual_rate': 10}

@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    properties: dict
    handler: Callable
    defaults: dict = field(default_factory=dict)

    @property
    def parameters(self):
        properties = {
            name: {'anyOf': [schema, {'type': 'null'}],
                   'description': f'Envie null para usar o valor padrão ({self.defaults[name]}).'}
            if name in self.defaults else schema
            for name, schema in self.properties.items()
        }
        return {'type': 'object', 'properties': properties, 'required': list(properties),
                'additionalProperties': False}

    def definition(self):
        return {'type': 'function', 'name': self.name, 'description': self.description,
                'parameters': self.parameters, 'strict': True}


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
        for month in range(MAX_MONTHS + 1):
            growth.append(annual_growth ** (Decimal(month) / 12))
            position = month % interval
            if month >= interval:
                contribution_factors[position] += growth[month - interval]
            balance = initial * growth[month] + contribution * contribution_factors[position]
            if balance >= goal:
                return {**result, 'reached': True, 'months': month, 'final_amount': money(balance)}
        return {**result, 'reached': False, 'months': None, 'searched_months': MAX_MONTHS,
                'final_amount': money(balance)}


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
        return {'currency': 'BRL', 'goal_amount': money(goal), 'months': months,
                'monthly_contribution': str(required.quantize(CENT, rounding=ROUND_CEILING)),
                'assumptions': ASSUMPTIONS}


TOOLS = {
    'simulate_investment': Tool(
        name='simulate_investment',
        description='Projeta o saldo final em BRL com juros compostos e aportes mensais.',
        properties={'initial_amount': INITIAL_AMOUNT, 'monthly_contribution': CONTRIBUTION_AMOUNT,
                    'annual_rate': ANNUAL_RATE, 'months': MONTHS},
        handler=simulate_investment,
        defaults={**INVESTMENT_DEFAULTS},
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
        defaults={**INVESTMENT_DEFAULTS},
    ),
    'contributionToGoal': Tool(
        name='contributionToGoal',
        description='Calcula o aporte mensal necessário para atingir uma meta em BRL '
                    'ao fim do prazo. Converta o prazo informado em meses.',
        properties={'goal_amount': GOAL_AMOUNT, 'initial_amount': INITIAL_AMOUNT,
                    'annual_rate': ANNUAL_RATE, 'months': MONTHS},
        handler=contribution_to_goal,
        defaults={**INVESTMENT_DEFAULTS},
    ),
}


def execute_tool(name, raw_arguments):
    tool = TOOLS.get(name)
    if tool is None:
        return {'name': name, 'status': 'error', 'error': 'Ferramenta não permitida.'}
    try:
        def reject_constant(value):
            raise ValueError('Número não finito.')
        arguments = json.loads(raw_arguments, parse_constant=reject_constant)
        Draft202012Validator(tool.parameters).validate(arguments)
    except (ValueError, TypeError, ValidationError):
        return {'name': name, 'status': 'error', 'error': 'Argumentos inválidos para a ferramenta.'}
    try:
        defaults_used = {name: value for name, value in tool.defaults.items()
                         if arguments[name] is None}
        arguments.update(defaults_used)
        result = tool.handler(**arguments)
        if defaults_used:
            result['defaults_used'] = defaults_used
        json.dumps(result, allow_nan=False)
        return {'name': name, 'status': 'success', 'arguments': arguments, 'result': result}
    except Exception:
        logger.exception('Falha na ferramenta %s', name)
        return {'name': name, 'status': 'error', 'error': 'Não foi possível executar a função.'}
