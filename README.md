# API do AI Investment Simulator

API Django + Django REST Framework para interpretar prompts com IA, validar e executar funções Python cadastradas e responder com texto e resultados estruturados. Integração OpenAI pela Responses API via HTTPX, isolada em `chat/services.py` para permitir outro provedor.

O chat oferece três cálculos com juros compostos, taxa anual efetiva e aportes no fim do mês. Valores monetários são calculados com Decimal e retornados como strings com duas casas. A simulação não considera impostos, taxas ou inflação.

| Ferramenta | Resultado |
| --- | --- |
| `simulate_investment` | Saldo final projetado para um prazo com aportes mensais |
| `timeToGoal` | Primeiro mês em que o saldo atinge a meta, com aportes mensais ou em intervalos de vários meses. A busca cobre até 600 meses |
| `contributionToGoal` | Aporte mensal necessário para atingir a meta ao fim do prazo, arredondado para cima ao centavo |

Para dados omitidos, o chat aplica os padrões do simulador quando pertinentes ao cálculo. A rentabilidade efetiva anual padrão é de 10%. As funções de meta exigem o valor desejado. Quando um padrão é aplicado, o chat o informa na resposta e registra o campo em `tool_results[].result.defaults_used`. Os valores efetivos usados no cálculo ficam em `tool_results[].arguments`.

## Executar

Requer Python 3.12–3.14.

```bash
cd backend
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock
cp .env.example .env
# Preencha OPENAI_API_KEY e ajuste DJANGO_SECRET_KEY no .env.
python manage.py migrate
python manage.py createsuperuser
python manage.py drf_create_token SEU_USUARIO
python manage.py runserver
```

O token deve ser mantido privado. As rotas de chat, ferramentas e histórico exigem `Authorization: Token ...`. Usuários podem ser provisionados pelas ferramentas de administração do Django; não há cadastro público nem endpoint de login nesta versão. Em produção, use HTTPS, servidor WSGI/ASGI, `DJANGO_DEBUG=False`, chave secreta própria e hosts/origens explícitos. `runserver` é apenas para desenvolvimento.

## Rotas

| Método | Rota | Uso |
| --- | --- | --- |
| GET | `/api/health/` | Disponibilidade, sem autenticação |
| POST | `/api/chat/` | Enviar prompt; `conversation_id` opcional para continuar |
| GET | `/api/conversations/<uuid>/` | Histórico da conversa do usuário autenticado |
| GET | `/api/tools/` | Ferramentas e esquemas disponíveis |

```bash
curl http://localhost:8000/api/chat/ \
  -H 'Authorization: Token SEU_TOKEN' \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Simule R$ 1000 iniciais, R$ 100 por mês, por 12 meses, com taxa efetiva anual de 12%."}'
```

Exemplo de estrutura de resposta (o texto varia conforme a IA):

```json
{
  "conversation_id": "ad7751b5-e755-457b-b2a5-b4fca29e57aa",
  "answer": "A simulação foi calculada com os parâmetros informados...",
  "tool_results": [
    {
      "name": "simulate_investment",
      "status": "success",
      "arguments": {"initial_amount": 1000, "monthly_contribution": 100, "annual_rate": 12, "months": 12},
      "result": {"currency": "BRL", "final_amount": "2384.65", "total_invested": "2200.00", "earnings": "184.65", "months": 12, "assumptions": "Taxa anual efetiva constante; aportes no fim do mês; sem impostos, inflação ou taxas."}
    }
  ]
}
```

Para continuar, envie `{"prompt":"Agora use 24 meses", "conversation_id":"UUID_DA_RESPOSTA"}`. A IA recebe as últimas 20 mensagens, incluindo os resultados anteriores. Os prompts e os resultados necessários são enviados à OpenAI; `store=False` desabilita o armazenamento da resposta por esse parâmetro, sem substituir as políticas de retenção do provedor.

## Conectar funções existentes

Em `chat/tools.py`, adicione uma instância de `Tool` ao dicionário `TOOLS`, com nome, descrição, esquema JSON e função Python em `handler`. Use um adaptador para mapear parâmetros para as funções do sistema. A validação ocorre no servidor com JSON Schema, independentemente da validação da IA. Apenas funções cadastradas são executadas; não há execução de código ou importação dinâmica a partir do prompt.

As ferramentas atuais são cálculos sem efeitos externos. Para operações que alterem dados, implemente autorização por usuário no serviço, confirmação explícita e idempotência antes de cadastrá-las. O registro atual não passa o usuário ao handler. O cliente deve aguardar a resposta antes de enviar outra mensagem para a mesma conversa; não há serialização de requisições simultâneas nesta versão.

Cada chamada retorna `status`, resultado ou erro; esses dados voltam à IA para compor a explicação. Falhas de uma ferramenta podem ser corrigidas em chamadas seguintes. O envelope `tool_results` é a fonte dos resultados executados. O texto da IA pode variar e não constitui um esquema de saída tipado.

Há limite de 5 etapas e 10 chamadas por requisição, configuráveis, timeout de 45 segundos por chamada ao provedor e limite de 30 requisições/minuto por usuário usando o cache local do Django. Em múltiplos processos, configure cache compartilhado para o throttle. Falhas do provedor retornam 502, timeout 504, chave ausente 503 e limite de etapas/chamadas 422. As mensagens só são persistidas após uma resposta concluída.

`requirements.lock` registra as versões verificadas; `requirements.txt` define os intervalos de atualização.

## Verificar

```bash
DJANGO_DEBUG=True python manage.py check
DJANGO_DEBUG=True python manage.py test
```

Os testes substituem o provedor: não utilizam chave, rede ou créditos da OpenAI.

Referências: [Function calling](https://developers.openai.com/api/docs/guides/function-calling) e [Django deployment checklist](https://docs.djangoproject.com/en/5.2/howto/deployment/checklist/).
