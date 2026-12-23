import uuid
from django.conf import settings
from django.db import models


class Conversation(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    created_at = models.DateTimeField(auto_now_add=True)


class Message(models.Model):
    conversation = models.ForeignKey(Conversation, related_name='messages', on_delete=models.CASCADE)
    role = models.CharField(max_length=10, choices=[('user', 'user'), ('assistant', 'assistant')])
    content = models.TextField()
    tool_results = models.JSONField(default=list)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['id']


class ChatRequest(models.Model):
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    client_turn_id = models.UUIDField()
    prompt = models.TextField()
    conversation_id_requested = models.UUIDField(null=True)
    assistant = models.OneToOneField(Message, null=True, on_delete=models.CASCADE)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=['user', 'client_turn_id'], name='chat_unique_client_turn'),
        ]


class RateSnapshot(models.Model):
    day = models.DateField(primary_key=True)
    quotes = models.JSONField(default=dict)


class SimulationContext(models.Model):
    conversation = models.ForeignKey(Conversation, on_delete=models.CASCADE,
                                     related_name='simulation_context')
    message = models.OneToOneField(Message, on_delete=models.CASCADE,
                                   related_name='simulation_context')
    initial_amount = models.FloatField(null=True)
    contribution_amount = models.FloatField(null=True)
    contribution_interval_months = models.PositiveSmallIntegerField(null=True)
    annual_rate = models.FloatField(null=True)
    months = models.PositiveSmallIntegerField(null=True)
    goal_amount = models.FloatField(null=True)
    monthly_income = models.FloatField(null=True)
    pending = models.BooleanField(default=False)

    class Meta:
        indexes = [models.Index(fields=['conversation', '-message'])]
