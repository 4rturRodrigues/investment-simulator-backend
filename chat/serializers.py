from rest_framework import serializers
from .models import Message


class ChatInputSerializer(serializers.Serializer):
    prompt = serializers.CharField(max_length=8000, trim_whitespace=True)
    conversation_id = serializers.UUIDField(required=False)
    client_turn_id = serializers.UUIDField(required=False)


class MessageSerializer(serializers.ModelSerializer):
    class Meta:
        model = Message
        fields = ['id', 'role', 'content', 'tool_results', 'created_at']
