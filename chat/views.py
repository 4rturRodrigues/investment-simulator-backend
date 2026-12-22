import json
from django.shortcuts import get_object_or_404
from django.db import transaction
from django.db.models import Max, OuterRef, Subquery
from django.db.models.functions import Substr
from rest_framework.permissions import AllowAny
from rest_framework.response import Response
from rest_framework.views import APIView
from .models import Conversation, Message
from .serializers import ChatInputSerializer, MessageSerializer
from .services import AIError, run_chat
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


class ConversationListView(APIView):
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
        ])


class ConversationView(APIView):
    def get(self, request, pk):
        conversation = get_object_or_404(Conversation, pk=pk, user=request.user)
        return Response({'conversation_id': str(conversation.id),
                         'messages': MessageSerializer(conversation.messages.all(), many=True).data})


class ChatView(APIView):
    def post(self, request):
        serializer = ChatInputSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data
        conversation = None
        history = []
        if 'conversation_id' in data:
            conversation = get_object_or_404(Conversation, pk=data['conversation_id'], user=request.user)
            recent = list(conversation.messages.order_by('-id')[:20])
            for message in reversed(recent):
                content = message.content
                if message.role == 'assistant' and message.tool_results:
                    content += '\nResultados anteriores: ' + json.dumps(message.tool_results, ensure_ascii=False)
                history.append({'role': message.role, 'content': content})
        try:
            result = run_chat(history, data['prompt'])
        except AIError as exc:
            return Response({'error': {'code': 'ai_error', 'message': str(exc)}}, status=exc.status_code)
        with transaction.atomic():
            if conversation is None:
                conversation = Conversation.objects.create(user=request.user)
            Message.objects.create(conversation=conversation, role='user', content=data['prompt'])
            Message.objects.create(conversation=conversation, role='assistant',
                                   content=result['answer'], tool_results=result['tool_results'])
        return Response({'conversation_id': str(conversation.id), **result})
