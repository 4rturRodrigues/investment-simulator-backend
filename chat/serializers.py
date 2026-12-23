from rest_framework import serializers
from .models import Message
from .services import present_tool_result, visible_answer


class ChatInputSerializer(serializers.Serializer):
    prompt = serializers.CharField(max_length=8000, trim_whitespace=True)
    conversation_id = serializers.UUIDField(required=False)
    client_turn_id = serializers.UUIDField(required=False)


class MessageSerializer(serializers.ModelSerializer):
    content = serializers.SerializerMethodField()
    tool_results = serializers.SerializerMethodField()

    def get_content(self, message):
        if message.role == 'assistant':
            return visible_answer(message.content, message.tool_results)
        return message.content

    def get_tool_results(self, message):
        return [present_tool_result(result) for result in message.tool_results]

    class Meta:
        model = Message
        fields = ['id', 'role', 'content', 'tool_results', 'created_at']
