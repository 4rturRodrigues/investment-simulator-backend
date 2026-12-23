import json
from dataclasses import replace

from jsonschema import Draft202012Validator

from .models import SimulationContext
from .tools import TOOLS, Tool, execute_tool, parse_arguments


FIELD_LABELS = {
    'initial_amount': 'investimento inicial',
    'monthly_contribution': 'aporte mensal',
    'contribution_amount': 'valor por aporte',
    'contribution_interval_months': 'intervalo entre aportes',
    'months': 'tempo de investimento',
    'goal_amount': 'valor da meta',
    'monthly_income': 'renda mensal desejada',
}

CONTEXT_TOOL = Tool(
    name='remember_simulation_inputs',
    description='Registra parâmetros gerais informados ou confirmados pelo usuário, mesmo sem cálculo. '
                'Preencha apenas os que foram informados ou confirmados neste pedido. '
                'Use null nos demais. Use monthly_contribution para aportes mensais.',
    properties={
        key: schema for tool in TOOLS.values() for key, schema in tool.properties.items()
        if key != 'scenario_title'
    },
    handler=None,
)
HISTORY_TOOL = Tool(
    name='show_recent_investments',
    description='Mostra projeções anteriores da conversa. Envie a quantidade pedida ou null '
                'para mostrar até os 5 últimos investimentos que podem ser simulados.',
    properties={'count': {'type': 'integer', 'minimum': 1}},
    handler=None,
)
SCENARIO_FIELDS = tuple(field for field in CONTEXT_TOOL.properties if field != 'monthly_contribution')
CHAT_TOOLS = {
    name: replace(tool, properties={
        **tool.properties,
        **({
            'annual_rate_source': {
                'anyOf': [
                    {'type': 'string', 'enum': ['user_request', 'requested_scenario']},
                    {'type': 'null'},
                ],
                'description': 'Use user_request para uma taxa escolhida ou confirmada neste pedido, '
                               'requested_scenario para a taxa de um cenário histórico solicitado '
                               'explicitamente, e null para usar a taxa mais recente.',
            },
        } if name in TOOLS else {}),
        'new_scenario': {
            'anyOf': [{'type': 'boolean'}, {'type': 'null'}],
            'description': 'Use true para uma hipótese ou cenário alternativo, inclusive "e se". '
                           'Use false ao responder à pergunta sobre um dado faltante do cenário em aberto.',
        },
    })
    for name, tool in {**TOOLS, CONTEXT_TOOL.name: CONTEXT_TOOL}.items()
}
CHAT_TOOLS[HISTORY_TOOL.name] = HISTORY_TOOL


def supplied_values(arguments):
    values = {key: value for key, value in arguments.items()
              if value is not None and key in CONTEXT_TOOL.properties}
    if 'monthly_contribution' in values:
        values['contribution_amount'] = values.pop('monthly_contribution')
        values['contribution_interval_months'] = 1
    return values


class TurnSimulationContext:
    def __init__(self, saved, conversation=None):
        self.saved = saved or {}
        self.conversation = conversation
        self.new_scenario = False
        self.updates = {}
        self.calculations = []
        self.missing = {}

    def prepare(self, name, raw_arguments):
        tool = CHAT_TOOLS[name]
        arguments = parse_arguments(name, raw_arguments)
        if isinstance(arguments, dict):
            arguments = {**dict.fromkeys(tool.properties), **arguments}
        Draft202012Validator(tool.argument_schema(use_context=True)).validate(arguments)
        if name == HISTORY_TOOL.name:
            return arguments, []

        self.new_scenario |= arguments.pop('new_scenario') is True
        if name == CONTEXT_TOOL.name:
            self.updates.update(supplied_values(arguments))
            return None, []

        saved = {**self.saved, **self.updates}
        rate_source = arguments.pop('annual_rate_source')
        if rate_source is None and 'annual_rate' in saved:
            arguments['annual_rate'] = None
        supplied = supplied_values(arguments)
        if rate_source == 'requested_scenario':
            supplied.pop('annual_rate', None)
        if saved.get('contribution_interval_months') == 1:
            saved['monthly_contribution'] = saved.get('contribution_amount')
        resolved = {key: saved.get(key) if value is None and key != 'scenario_title' else value
                    for key, value in arguments.items()}
        missing = [label for key, label in FIELD_LABELS.items()
                   if key in resolved and resolved[key] is None]
        self.missing[name] = missing
        self.calculations.append(supplied)
        return resolved, missing

    def values_to_save(self):
        if len(self.calculations) > 1:
            return self.updates
        supplied = self.calculations[0] if self.calculations else {}
        return {**supplied, **self.updates}

    def is_pending(self, results):
        if any(item['status'] == 'success' for item in results):
            return False
        if self.calculations:
            return True
        values = {**self.saved, **self.updates}
        return any(field not in values for field in ('initial_amount', 'contribution_amount', 'months'))

    def recent_investments(self, count):
        results = []
        limit = count if count is not None else 5
        if self.conversation is None:
            return results
        rows = self.conversation.simulation_context.filter(
            initial_amount__isnull=False, contribution_amount__isnull=False,
            contribution_interval_months=1, months__isnull=False,
        ).order_by('-message_id')
        seen = set()
        for row in rows.values_list('initial_amount', 'contribution_amount', 'months', 'annual_rate').iterator():
            if row in seen:
                continue
            seen.add(row)
            initial, contribution, months, rate = row
            result = execute_tool('simulate_investment', json.dumps({
                'initial_amount': initial, 'monthly_contribution': contribution,
                'months': months, 'annual_rate': rate,
                'scenario_title': f'Investimento {len(results) + 1}',
            }))
            if result['status'] == 'success':
                results.append(result)
                if len(results) >= limit:
                    break
        return [scenario for result in results for scenario in result.get('scenarios', [result])]


def load_simulation_context(conversation, through_message_id):
    latest = conversation.simulation_context.filter(message_id__lte=through_message_id).order_by(
        '-message_id',
    ).values(*SCENARIO_FIELDS).first()
    return {field: value for field, value in (latest or {}).items() if value is not None}


def save_simulation_context(conversation, message, values, *, base, pending, new_scenario):
    if not values:
        return
    latest = conversation.simulation_context.order_by('-message_id').first()
    previous = {field: getattr(latest, field) if latest else None for field in SCENARIO_FIELDS}
    snapshot = {**dict.fromkeys(SCENARIO_FIELDS), **(base if base is not None else previous), **values}
    changes = {field: value for field, value in snapshot.items() if value != previous[field]}
    if not changes:
        if latest and latest.pending and not pending:
            latest.pending = False
            latest.save(update_fields=['pending'])
        return
    if latest and latest.pending and not new_scenario and all(previous[field] is None for field in changes):
        for field, value in changes.items():
            setattr(latest, field, value)
        latest.pending = pending
        latest.save(update_fields=[*changes, 'pending'])
        return
    SimulationContext.objects.create(
        conversation=conversation, message=message, pending=pending, **snapshot,
    )
