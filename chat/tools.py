"""Registro explícito: somente funções cadastradas podem ser executadas pela IA."""
import json
import logging
from dataclasses import dataclass
from decimal import Decimal, localcontext
from typing import Callable
from jsonschema import Draft202012Validator, ValidationError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    handler: Callable

    def definition(self):
        return {'type': 'function', 'name': self.name, 'description': self.description,
                'parameters': self.parameters, 'strict': True}


def simulate_investment(*, initial_amount, monthly_contribution, annual_rate, months):
    """Taxa anual efetiva; aportes ao final do mês; sem impostos ou taxas."""
    with localcontext() as ctx:
        ctx.prec = 40
        balance = Decimal(str(initial_amount))
        contribution = Decimal(str(monthly_contribution))
        monthly_rate = (1 + Decimal(str(annual_rate)) / 100) ** (Decimal(1) / 12) - 1
        for _ in range(months):
            balance = balance * (1 + monthly_rate) + contribution
        invested = Decimal(str(initial_amount)) + contribution * months
        money = lambda value: str(value.quantize(Decimal('0.01')))
        return {'currency': 'BRL', 'final_amount': money(balance),
                'total_invested': money(invested), 'earnings': money(balance - invested),
                'months': months, 'assumptions': 'Taxa anual efetiva constante; aportes no fim do mês; sem impostos, inflação ou taxas.'}


TOOLS = {
    'simulate_investment': Tool(
        name='simulate_investment',
        description='Simula juros compostos em BRL. Solicite todos os parâmetros ao usuário; não presuma rentabilidade.',
        parameters={'type': 'object', 'properties': {
            'initial_amount': {'type': 'number', 'minimum': 0, 'maximum': 1e12},
            'monthly_contribution': {'type': 'number', 'minimum': 0, 'maximum': 1e9},
            'annual_rate': {'type': 'number', 'minimum': -99, 'maximum': 100},
            'months': {'type': 'integer', 'minimum': 1, 'maximum': 600},
        }, 'required': ['initial_amount', 'monthly_contribution', 'annual_rate', 'months'],
           'additionalProperties': False},
        handler=simulate_investment,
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
        result = tool.handler(**arguments)
        json.dumps(result, allow_nan=False)
        return {'name': name, 'status': 'success', 'arguments': arguments, 'result': result}
    except Exception:
        logger.exception('Falha na ferramenta %s', name)
        return {'name': name, 'status': 'error', 'error': 'Não foi possível executar a função.'}
