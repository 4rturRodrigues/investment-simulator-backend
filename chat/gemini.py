import json

import httpx
from django.conf import settings

from .services import AIError, INSTRUCTIONS
from .simulation_context import CHAT_TOOLS


FUNCTION_CALL_INSTRUCTIONS = (
    'Para pedidos de projeção, comparação, cálculo de meta ou renda mensal, chame as funções '
    'declaradas pela API antes de responder, desde que os dados obrigatórios estejam '
    'disponíveis. Inclua os resultados relevantes na resposta conforme as instruções acima.'
)


class GeminiProvider:
    def __init__(self):
        if not settings.GEMINI_API_KEY:
            raise AIError('Configure GEMINI_API_KEY no servidor.', 503)
        self.headers = {'x-goog-api-key': settings.GEMINI_API_KEY}
        self.endpoint = f'https://generativelanguage.googleapis.com/v1beta/models/{settings.GEMINI_MODEL}'

    def request_body(self, messages):
        contents = []
        calls = {}
        instructions = [{'text': INSTRUCTIONS}, {'text': FUNCTION_CALL_INSTRUCTIONS}]
        for item in messages:
            if item.get('type') == 'gemini_model_turn':
                contents.append({'role': 'model', 'parts': item['parts']})
                calls.clear()
            elif item.get('type') == 'function_call':
                calls[item['call_id']] = item
            elif item.get('type') == 'function_call_output':
                call = calls[item['call_id']]
                result = {'name': call['name'], 'response': json.loads(item['output'])}
                if 'gemini_id' in call:
                    result['id'] = call['gemini_id']
                part = {'functionResponse': result}
                if contents[-1]['role'] == 'user':
                    contents[-1]['parts'].append(part)
                else:
                    contents.append({'role': 'user', 'parts': [part]})
            elif item.get('role') == 'developer':
                instructions.append({'text': item['content']})
            elif isinstance(item.get('content'), str):
                role = 'model' if item['role'] == 'assistant' else 'user'
                contents.append({'role': role, 'parts': [{'text': item['content']}]})

        return {
            'systemInstruction': {'parts': instructions},
            'contents': contents,
            'tools': [{'functionDeclarations': [
                {'name': tool.name, 'description': tool.description,
                 'parametersJsonSchema': tool.argument_schema(use_context=True)}
                for tool in CHAT_TOOLS.values()
            ]}],
            'toolConfig': {'functionCallingConfig': {'mode': 'VALIDATED'}},
        }

    @staticmethod
    def output(parts, finish_reason):
        if finish_reason != 'STOP' or not parts:
            raise AIError('O Gemini retornou uma resposta incompleta.')

        # Replay the original parts so function calls keep their thought signatures.
        output = [{'type': 'gemini_model_turn', 'parts': parts}]
        text = ''.join(part.get('text', '') for part in parts if not part.get('thought'))
        if text:
            output.append({'type': 'message', 'content': [{'type': 'output_text', 'text': text}]})
        for index, part in enumerate(parts):
            if call := part.get('functionCall'):
                item = {
                    'type': 'function_call', 'call_id': str(index), 'name': call['name'],
                    'arguments': json.dumps(call.get('args', {}), ensure_ascii=False),
                }
                if call_id := call.get('id'):
                    item['gemini_id'] = call_id
                output.append(item)
        return output

    def respond(self, messages):
        try:
            with httpx.Client(timeout=45) as client:
                response = client.post(
                    f'{self.endpoint}:generateContent', headers=self.headers,
                    json=self.request_body(messages),
                )
                response.raise_for_status()
                candidate = next(iter(response.json().get('candidates', [])), {})
                parts = candidate.get('content', {}).get('parts', [])
                return {'output': self.output(parts, candidate.get('finishReason'))}
        except httpx.TimeoutException as exc:
            raise AIError('O Gemini excedeu o tempo limite.', 504) from exc
        except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError) as exc:
            raise AIError('Não foi possível obter uma resposta do Gemini.') from exc

    async def stream(self, messages, client):
        try:
            async with client.stream(
                'POST', f'{self.endpoint}:streamGenerateContent', params={'alt': 'sse'},
                headers=self.headers, json=self.request_body(messages),
            ) as response:
                response.raise_for_status()
                parts = []
                finish_reason = None
                data = []
                async for line in response.aiter_lines():
                    if line.startswith('data:'):
                        data.append(line[5:].lstrip(' '))
                    elif not line and data:
                        event = json.loads('\n'.join(data))
                        data.clear()
                        if 'error' in event:
                            raise AIError('O Gemini interrompeu a resposta.')
                        candidate = next(iter(event.get('candidates', [])), {})
                        finish_reason = candidate.get('finishReason') or finish_reason
                        new_parts = candidate.get('content', {}).get('parts', [])
                        parts.extend(new_parts)
                        for part in new_parts:
                            if not part.get('thought') and (text := part.get('text')):
                                yield 'delta', text
                yield 'completed', self.output(parts, finish_reason)
        except httpx.TimeoutException as exc:
            raise AIError('O Gemini excedeu o tempo limite.', 504) from exc
        except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError) as exc:
            raise AIError('Não foi possível obter uma resposta do Gemini.') from exc
