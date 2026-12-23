# API do AI Investment Simulator

API Django + Django REST Framework para interpretar prompts com IA, validar e executar funções Python cadastradas e responder com texto e resultados estruturados. Integração OpenAI pela Responses API via HTTPX, isolada em `chat/services.py` para permitir outro provedor.

O chat oferece quatro cálculos com juros compostos, taxa anual efetiva e aportes no fim do mês. Valores monetários são calculados com Decimal e retornados como strings com duas casas. A simulação não considera impostos, taxas ou inflação.

| Ferramenta | Resultado |
| --- | --- |
| `simulate_investment` | Saldo final projetado para um prazo com aportes mensais |
| `timeToGoal` | Primeiro mês em que o saldo atinge a meta, com aportes mensais ou em intervalos de vários meses. A busca cobre até 600 meses |
| `contributionToGoal` | Aporte mensal necessário para atingir a meta ao fim do prazo, arredondado para cima ao centavo |
| `capitalForMonthlyIncome` | Capital necessário para obter uma renda mensal bruta preservando o principal nominal, arredondado para cima ao centavo |

Quando o usuário omite a rentabilidade, o servidor usa a taxa mais recente salva para a conversa. Se nenhuma taxa informada estiver disponível, a ferramenta calcula um cenário para cada referência disponível entre Selic e CDI. A taxa efetivamente aplicada fica em `tool_results[].arguments.annual_rate`. O campo `tool_results[].result.rate_reference` registra a referência, a fonte e a data da observação. Uma taxa explícita gera um único cenário.

O chat pede os demais dados obrigatórios quando eles não aparecem nas mensagens do usuário. Pode sugerir valores para completar a simulação e só os aplica depois que o usuário confirmar.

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
uvicorn config.asgi:application --host 127.0.0.1 --port 8000
```

Para observar o texto chegando em etapas no chat local, configure
`CHAT_STREAM_TEST_DELAY_MS=150` no `.env` com `DJANGO_DEBUG=True` e reinicie o Uvicorn.
O backend divide os eventos de texto dos novos turnos em trechos menores e aplica
esse intervalo em milissegundos. Use `0` para testar a cadência original do provedor.

O backend consulta as referências uma vez por dia no primeiro pedido elegível e reutiliza a última observação disponível se a consulta falhar. O chat identifica a Selic e o CDI como referências do Banco Central, exibe suas datas e oferece a opção de escolher outra taxa. Se ambas estiverem indisponíveis, o chat solicita uma rentabilidade. Para atualizar os dados antes do primeiro pedido, agende `python manage.py refresh_rates` uma vez ao dia no ambiente do backend.

O frontend abre uma sessão de visitante automaticamente no primeiro envio. O histórico usa o cookie de sessão do Django e os POSTs do navegador usam proteção CSRF. Clientes externos podem usar `Authorization: Token ...` com um usuário e token provisionados pelo Django. O limite padrão agregado de visitantes é de 120 requisições de sessão ou chat por minuto por endereço IP visto pelo Django. Configure `CHAT_GUEST_RATE` conforme o tráfego e a topologia do proxy. Em produção, use HTTPS, servidor ASGI, `DJANGO_DEBUG=False`, chave secreta própria e hosts/origens explícitos. O modo WSGI entrega a resposta JSON completa. Em produção, encaminhe a rota de chat sem buffering e configure o timeout total do proxy para comportar os 240 segundos da execução.

## Rotas

| Método | Rota | Uso |
| --- | --- | --- |
| GET | `/api/health/` | Disponibilidade, sem autenticação |
| GET/POST | `/api/chat/session/` | Consultar a sessão e obter CSRF / iniciar uma sessão de visitante |
| POST | `/api/chat/` | Enviar prompt; `conversation_id` opcional para continuar |
| GET | `/api/conversations/<uuid>/` | Histórico da conversa do usuário autenticado |
| GET | `/api/tools/` | Ferramentas e esquemas disponíveis |

```bash
curl http://localhost:8000/api/chat/ \
  -H 'Authorization: Token SEU_TOKEN' \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Simule R$ 1000 iniciais, R$ 100 por mês, por 12 meses, com taxa efetiva anual de 12%."}'
```

Para observar os eventos conforme são entregues, acrescente `-N -H 'Accept: application/x-ndjson'` ao comando. Cada linha contém um objeto JSON. O servidor fornece `answer_delta` para texto, `answer_reset` para substituir texto provisório, `tool_result` para resultados validados e `heartbeat` durante a espera. O evento `done` informa `conversation_id` e `turn_id` após a gravação. Um evento `error` encerra o stream com falha.

Clientes podem enviar `client_turn_id` como UUID. Se perderem a conexão, podem reenviar o mesmo prompt, conversa e UUID para recuperar um turno gravado. Um turno em andamento devolve HTTP 409. O servidor descarta uma tentativa interrompida antes da gravação, permitindo reenviar o pedido.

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

### Histórico de cenários

`SimulationContext` guarda uma cópia dos parâmetros vigentes por cenário. Uma resposta
que só preenche campos ausentes de um cenário pendente atualiza esse registro. Uma
alternativa explícita ou uma mudança em um valor definido cria outro registro quando
os parâmetros mudam. Pedidos sem mudança e consultas ao histórico não criam registros.

Duplicamos os valores herdados nas colunas do cenário novo. Essa decisão mantém cada
cenário consultável em uma linha, sem chaves estrangeiras entre cenários e sem junções
para reconstruir os parâmetros de uma projeção histórica. O custo é a repetição de
alguns valores entre cenários.

Quando o usuário pede para mostrar investimentos anteriores sem dizer quantos, o
chat busca até cinco projeções simuláveis da conversa, da mais recente para a mais
antiga. A interface reúne as séries em um gráfico quando o usuário pede um gráfico
comparativo e exibe os gráficos individualmente quando ele pede gráficos separados.
