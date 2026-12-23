import asyncio
import json
import logging
import re
from contextlib import aclosing
from datetime import timedelta
from uuid import uuid4

from asgiref.sync import sync_to_async
from django.conf import settings
from django.contrib.auth import get_user_model, login
from django.core.handlers.asgi import ASGIRequest
from django.db import transaction
from django.db.models import Max, OuterRef, Subquery
from django.db.models.functions import Substr
from django.http import StreamingHttpResponse
from django.middleware.csrf import get_token
from django.shortcuts import get_object_or_404
from django.utils import timezone
from django.utils.decorators import method_decorator
from django.views.decorators.csrf import csrf_protect
from rest_framework.authentication import SessionAuthentication, TokenAuthentication
from rest_framework.negotiation import DefaultContentNegotiation
from rest_framework.permissions import AllowAny
from rest_framework.response import Response
from rest_framework.throttling import SimpleRateThrottle, UserRateThrottle
from rest_framework.views import APIView
from .models import ChatRequest, Conversation, Message
from .serializers import ChatInputSerializer, MessageSerializer
from .services import (
    AIError, format_tool_results, get_ai_provider, present_tool_result, run_chat, stream_chat,
    visible_answer,
)
from .simulation_context import load_simulation_context, save_simulation_context
from .tools import TOOLS


class HealthView(APIView):
    permission_classes = [AllowAny]
    authentication_classes = []
    throttle_classes = []

    def get(self, request):
        return Response({'status': 'ok'})


class ToolsView(APIView):
    def get(self, request):
        return Response({'tools': [tool.definition() for tool in TOOLS.values()]})


class GuestChatThrottle(SimpleRateThrottle):
    scope = 'guest_chat'

    def get_cache_key(self, request, view):
        if not request.user.is_authenticated or request.session.get('chat_guest'):
            return self.cache_format % {'scope': self.scope, 'ident': request.META.get('REMOTE_ADDR', '')}
        return None


class ChatAPIView(APIView):
    authentication_classes = [TokenAuthentication, SessionAuthentication]


@method_decorator(csrf_protect, name='dispatch')
class ChatSessionView(ChatAPIView):
    authentication_classes = [SessionAuthentication]
    permission_classes = [AllowAny]
    throttle_classes = []

    def session_response(self, request):
        return Response({
            'authenticated': request._request.user.is_authenticated,
            'csrf_token': get_token(request._request),
        }, headers={'Cache-Control': 'no-store'})

    def get(self, request):
        return self.session_response(request)

    def post(self, request):
        browser = request._request
        if not browser.user.is_authenticated:
            throttle = GuestChatThrottle()
            if not throttle.allow_request(request, self):
                self.throttled(request, throttle.wait())
            user = get_user_model().objects.create_user(username=f'chat-{uuid4().hex}')
            login(browser, user)
            browser.session['chat_guest'] = True
        return self.session_response(request)


class ConversationListView(ChatAPIView):
    def get(self, request):
        first_prompt = Message.objects.filter(
            conversation_id=OuterRef('pk'), role='user',
        ).order_by('id').annotate(preview=Substr('content', 1, 80)).values('preview')[:1]
        conversations = Conversation.objects.filter(user=request.user).annotate(
            preview=Subquery(first_prompt),
            last_message_at=Max('messages__created_at'),
        ).order_by('-last_message_at', '-created_at', 'id')
        return Response([
            {
                'conversation_id': str(conversation.id),
                'title': (conversation.preview or '').split('\n\n', 1)[0] or 'Conversa',
            }
            for conversation in conversations
        ], headers={'Cache-Control': 'no-store'})


class ConversationView(ChatAPIView):
    def get(self, request, pk):
        conversation = get_object_or_404(Conversation, pk=pk, user=request.user)
        return Response({
            'conversation_id': str(conversation.id),
            'messages': MessageSerializer(conversation.messages.all(), many=True).data,
        }, headers={'Cache-Control': 'no-store'})


NDJSON = 'application/x-ndjson'
STREAM_TIMEOUT = 240
TURN_RESERVATION_TIMEOUT = timedelta(seconds=STREAM_TIMEOUT + 60)
logger = logging.getLogger(__name__)


class ChatNegotiation(DefaultContentNegotiation):
    def select_renderer(self, request, renderers, format_suffix=None):
        if request.headers.get('Accept') == NDJSON:
            # Validation and authentication errors are still DRF JSON responses.
            return renderers[0], renderers[0].media_type
        return super().select_renderer(request, renderers, format_suffix)


def reserve_turn(user_id, data):
    key = data.get('client_turn_id')
    if key is None:
        return None, True
    requests = ChatRequest.objects.filter(user_id=user_id, client_turn_id=key)
    requests.filter(assistant__isnull=True, created_at__lt=timezone.now() - TURN_RESERVATION_TIMEOUT).delete()
    return ChatRequest.objects.get_or_create(
        user_id=user_id, client_turn_id=key,
        defaults={'prompt': data['prompt'], 'conversation_id_requested': data.get('conversation_id')},
    )


def release_turn(reservation):
    if reservation is not None:
        ChatRequest.objects.filter(pk=reservation.pk, assistant__isnull=True).delete()


def save_turn(user_id, conversation, prompt, result, reservation):
    with transaction.atomic():
        if conversation is None:
            conversation = Conversation.objects.create(user_id=user_id)
        elif result.get('simulation_context'):
            Conversation.objects.select_for_update().get(pk=conversation.pk)
        user_message = Message.objects.create(conversation=conversation, role='user', content=prompt)
        save_simulation_context(
            conversation, user_message, result.get('simulation_context', {}),
            base=result.get('simulation_base'), pending=result.get('pending_simulation', False),
            new_scenario=result.get('new_scenario', False),
        )
        assistant = Message.objects.create(conversation=conversation, role='assistant',
                                           content=result['answer'], tool_results=result['tool_results'])
        if reservation is not None:
            updated = ChatRequest.objects.filter(pk=reservation.pk, assistant__isnull=True).update(
                assistant=assistant,
            )
            if not updated:
                raise AIError('A execução expirou.', 409)
    return str(conversation.id), assistant.id


def line(event):
    return json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n'


class ChatStreamingResponse(StreamingHttpResponse):
    def __init__(self, events):
        self.events = events
        super().__init__(
            events, content_type=f'{NDJSON}; charset=utf-8',
            headers={'Cache-Control': 'no-store, no-transform', 'X-Accel-Buffering': 'no'},
        )

    async def __aiter__(self):
        # Close the producer even when the socket closes during a write.
        async with aclosing(self.events) as events:
            async for event in events:
                yield self.make_bytes(event)


async def replay(assistant):
    yield line({'type': 'answer_delta', 'text': visible_answer(assistant.content, assistant.tool_results)})
    for result in assistant.tool_results:
        yield line({'type': 'tool_result', 'tool_result': present_tool_result(result)})
    yield line({'type': 'done', 'conversation_id': str(assistant.conversation_id),
                'turn_id': assistant.id})


async def produce_events(queue, history, prompt, provider, saved_context, conversation):
    try:
        events = stream_chat(
            history, prompt, provider, saved_context=saved_context, conversation=conversation,
        )
        async with aclosing(events):
            async for event in events:
                await queue.put(event)
    except Exception as exc:
        await queue.put(exc)


async def stream_turn(user_id, conversation, prompt, history, provider, reservation, saved_context=None):
    queue = asyncio.Queue(maxsize=1)
    producer = asyncio.create_task(produce_events(queue, history, prompt, provider, saved_context, conversation))
    test_delay = settings.CHAT_STREAM_TEST_DELAY_MS / 1000
    try:
        yield line({'type': 'heartbeat'})
        loop = asyncio.get_running_loop()
        deadline = loop.time() + STREAM_TIMEOUT
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise AIError('A resposta excedeu o tempo limite.', 504)
            try:
                event = await asyncio.wait_for(queue.get(), timeout=min(10, remaining))
            except TimeoutError:
                if remaining > 10:
                    yield line({'type': 'heartbeat'})
                continue
            if isinstance(event, Exception):
                raise event
            if event['type'] == 'complete':
                conversation_id, turn_id = await sync_to_async(save_turn)(
                    user_id, conversation, prompt, event, reservation,
                )
                reservation = None
                yield line({'type': 'done', 'conversation_id': conversation_id, 'turn_id': turn_id})
                return
            if event['type'] == 'tool_result':
                yield line({**event, 'tool_result': present_tool_result(event['tool_result'])})
            elif test_delay and event['type'] == 'answer_delta':
                # Preserve whitespace and make even a single provider chunk visible in stages.
                for text in re.findall(r'\S+\s*|\s+', event['text']):
                    await asyncio.sleep(min(test_delay, max(0, deadline - loop.time())))
                    if loop.time() >= deadline:
                        raise AIError('A resposta excedeu o tempo limite.', 504)
                    yield line({'type': 'answer_delta', 'text': text})
            else:
                yield line(event)
    except AIError as exc:
        yield line({'type': 'error', 'code': 'ai_error', 'message': str(exc)})
    except Exception:
        logger.exception('Falha na transmissão do chat.')
        yield line({'type': 'error', 'code': 'chat_error',
                    'message': 'Não foi possível concluir a resposta.'})
    finally:
        producer.cancel()
        await asyncio.gather(producer, return_exceptions=True)
        if reservation is not None:
            await sync_to_async(release_turn)(reservation)


class ChatView(ChatAPIView):
    throttle_classes = [UserRateThrottle, GuestChatThrottle]
    content_negotiation_class = ChatNegotiation

    def post(self, request):
        serializer = ChatInputSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data
        conversation = None
        history = []
        saved_context = {}
        if 'conversation_id' in data:
            conversation = get_object_or_404(Conversation, pk=data['conversation_id'], user=request.user)
            recent = list(conversation.messages.order_by('-id')[:20])
            if recent:
                saved_context = load_simulation_context(conversation, recent[0].id)
                # Old turns have no structured record. Only user messages can supply those inputs.
                legacy = conversation.messages.filter(
                    role='user', id__lt=recent[-1].id, simulation_context__isnull=True,
                )
                first_scenario = conversation.simulation_context.order_by('message_id').values('message_id')[:1]
                if saved_context:
                    legacy = legacy.filter(id__lt=Subquery(first_scenario))
                history.extend(legacy.values('role', 'content'))
            for message in reversed(recent):
                content = message.content
                if message.role == 'assistant':
                    content = visible_answer(content, message.tool_results)
                    if results := format_tool_results(message.tool_results):
                        if results not in content:
                            content += '\nResultados anteriores:\n' + results
                history.append({'role': message.role, 'content': content})

        streaming = request.headers.get('Accept') == NDJSON and isinstance(request._request, ASGIRequest)
        reservation, created = reserve_turn(request.user.pk, data)
        if not created:
            if (reservation.prompt != data['prompt'] or
                    reservation.conversation_id_requested != data.get('conversation_id')):
                return Response({'error': {'code': 'turn_mismatch'}}, status=409)
            if reservation.assistant_id is None:
                return Response({'error': {'code': 'turn_in_progress'}}, status=409)
            assistant = reservation.assistant
            if streaming:
                return ChatStreamingResponse(replay(assistant))
            return Response({'conversation_id': str(assistant.conversation_id),
                             'answer': visible_answer(assistant.content, assistant.tool_results),
                             'tool_results': [present_tool_result(item) for item in assistant.tool_results]})

        # The streaming iterator owns the reservation once the response is returned.
        handed_off = False
        try:
            if streaming:
                provider = get_ai_provider()
                response = ChatStreamingResponse(stream_turn(
                    request.user.pk, conversation, data['prompt'], history, provider, reservation, saved_context,
                ))
                handed_off = True
                return response
            context = {'saved_context': saved_context}
            if conversation is not None:
                context['conversation'] = conversation
            result = run_chat(history, data['prompt'], **context)
            conversation_id, _ = save_turn(request.user.pk, conversation, data['prompt'], result, reservation)
            return Response({
                'conversation_id': conversation_id,
                'answer': result['answer'],
                'tool_results': [present_tool_result(item) for item in result['tool_results']],
            })
        except AIError as exc:
            return Response({'error': {'code': 'ai_error', 'message': str(exc)}}, status=exc.status_code)
        finally:
            if reservation is not None and not handed_off:
                release_turn(reservation)
